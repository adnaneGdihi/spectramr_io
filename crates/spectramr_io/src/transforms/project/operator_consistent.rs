//! `OperatorConsistentAugmentation` (`data/transforms/operator_consistent_augmentation.py:102`):
//! per sample, `x = sense_adjoint(k_source, S, normalize=True)` (`kernels::fft::fft2c` inverse and
//! `coils::combine::sense_floor_threads`, the owner's 1e-2 relative floor), one drawn grid element
//! `T_g` applied to `x` and to the maps, and every declared k-space key replaced by
//! `M fft2c(T_g x T_g S) + scale L w (M > 0)`, `M` the key's own support, `L` the noise sampler's
//! Cholesky factor (the owner's, handed over at construction) and `scale = sigma / sqrt(mean
//! variance)`; the maps written back through `set_coil_maps`, and the record string under
//! `operator_consistent_augmentation_record`. The numerics are `operator_sim`. The chain-head
//! mounting (`mount_at_chain_head`) is the builder's and is not ported.
//!
//! Compute precision: float64 when the source k-space is float64 or the maps complex128 (torch's
//! promotion), else float32 (float16 k-space is computed in float32, as the owner's working
//! complex64). In the mixed case the owner's inverse FFT of a float32 source runs in complex64
//! and this one in complex128: within the FFT tolerance. Equivalence given the owner's draws:
//! the maps bitwise (an index map), the k-space within `FFT_RTOL` 1e-6 of its peak. Refusals:
//! the owner's errors and messages; maps and k-space keys whose canonical shapes differ from the
//! source's are refused by name (the owner would broadcast a singleton dimension).
//! Draws: the element and each key's noise from Philox streams keyed as the owner's
//! `per_sample_generator` (`(run_seed, file_id, slice_index, salt)`, pass 0), equal in
//! distribution only; for parity the owner's element and each key's complex normals `w`
//! `(D, PE, RO, C)` (after the owner's division by sqrt 2) replay as
//! `OperatorConsistentAugmentation.{element, noise}` (`operator_spec`).
//! Peak memory: the maps (canonical, transformed, compute copy) and per key the buffers of
//! `operator_sim::resimulate`.

use super::super::super::coils::combine::{SENSE_MIN_SUPPORT_FRAC, sense_floor_threads};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::linalg::C64;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{PeAxis, TensorLayout, perm};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use super::coils::{MAGNITUDE_MAPS, MAPS, set_coil_maps};
use super::layout::permuted;
use super::operator_sim::{
    Element, Group, apply_element, complex_as, key_canonical, key_tio, resimulate, support,
};
use num_complex::Complex;

pub const NAME: &str = "operator_consistent_augmentation";
pub const STAMP_KEY: &str = "operator_consistent_augmentation_record";
/// The element stream's salt; a key's noise stream is salted by [`noise_salt`].
pub const ELEMENT_SALT: &str = "('g', 0)";

pub fn noise_salt(key: &str) -> String {
    format!("('noise', {}, 0)", pyrepr::string(key))
}

/// The record string the stage stamps for element `el`.
pub fn stamp(el: Element, sigma: f64) -> String {
    format!(
        "group={};shift=({}, {});sigma={}",
        el.group.value(),
        el.shift.0,
        el.shift.1,
        pyrepr::general(sigma, 6)
    )
}
/// The SENSE floor, owned by `coils::combine`.
pub const MIN_SUPPORT_FRAC: f64 = SENSE_MIN_SUPPORT_FRAC;

/// The owner's draws (parity): the element and, per key, its `(D, PE, RO, C)` normals `w`.
pub struct Given {
    pub element: Element,
    pub noise: Vec<(String, Vec<C64>)>,
}

pub struct OperatorConsistent {
    pub groups: Vec<Group>,
    pub sigma: f64,
    pub max_shift: i64,
    pub pe: PeAxis,
    pub kspace_keys: Vec<String>,
    pub source_key: String,
    pub run_seed: Option<i64>,
    /// The sampler's Cholesky factor `L` (`C x C`, row-major) and `sigma / sqrt(mean variance)`.
    pub chol: Vec<C64>,
    pub noise_scale: f64,
    pub non_coil: Vec<String>,
}

impl OperatorConsistent {
    /// The owner's element draw: the group index, then the `SHIFT` roll pair.
    fn element(&self, s: &Subject<'_>, ctx: &StageCtx, given: Option<&Given>) -> Result<Element> {
        let st = StageCtx::per_sample_stream(s, NAME, self.run_seed, Some(ELEMENT_SALT))?;
        if let Some(g) = given {
            return Ok(g.element);
        }
        ctx.open("OperatorConsistentAugmentation")?;
        self.drawn(&st)
    }

    /// The element drawn from the sample's `('g', 0)` stream `st`.
    pub fn drawn(&self, st: &Stream) -> Result<Element> {
        let mut i = [0u64; 1];
        st.fill_below(self.groups.len() as u64, 0, &mut i)?;
        let group = self.groups[i[0] as usize];
        if group != Group::Shift {
            return Ok(Element {
                group,
                shift: (0, 0),
            });
        }
        let m = self.max_shift;
        let mut k = [0u64; 2];
        st.fill_below((2 * m + 1) as u64, 1, &mut k)?;
        Ok(Element {
            group,
            shift: (k[0] as i64 - m, k[1] as i64 - m),
        })
    }

    /// Key `key`'s standard complex normals `(D, C, PE, RO)`, given or drawn.
    fn noise(
        &self,
        s: &Subject<'_>,
        key: &str,
        [d, c, p, r]: [usize; 4],
        t: usize,
        given: Option<&Given>,
    ) -> Result<Vec<C64>> {
        let salt = noise_salt(key);
        let st = StageCtx::per_sample_stream(s, NAME, self.run_seed, Some(&salt))?;
        let n = d * c * p * r;
        let mut w = vec![C64::new(0.0, 0.0); n];
        if let Some(g) = given {
            let (_, v) = (g.noise.iter().find(|(k, _)| k == key))
                .ok_or_else(|| Error::Value(format!("given noise has no key {key:?}")))?;
            if v.len() != n {
                return Err(Error::Value(format!(
                    "given noise for {key:?}: {} of {n}",
                    v.len()
                )));
            }
            permute_threads(v, &[d, p, r, c], &[0, 3, 1, 2], &mut w, t)?;
            return Ok(w);
        }
        let (mut re, mut im) = (vec![0f64; n], vec![0f64; n]);
        st.fill_normal_f64(0, &mut re)?;
        st.fill_normal_f64(n as u64, &mut im)?;
        let k = std::f64::consts::SQRT_2;
        for ((o, a), b) in w.iter_mut().zip(re).zip(im) {
            *o = C64::new(a / k, b / k);
        }
        Ok(w)
    }

    fn checks(&self, s: &Subject<'_>) -> Result<()> {
        let missing: Vec<&str> = (self.kspace_keys.iter().map(String::as_str))
            .chain([MAPS])
            .filter(|k| !s.contains(k))
            .collect();
        if !missing.is_empty() {
            return Err(Error::Value(format!(
                "{NAME} needs {} in the subject, which has {}.",
                pyrepr::list(&missing),
                pyrepr::list(&s.sorted_keys())
            )));
        }
        let stray: Vec<&str> = (s.images(false).iter().map(|(n, _)| *n))
            .filter(|n| !self.non_coil.iter().any(|k| k == n) && *n != MAPS && *n != MAGNITUDE_MAPS)
            .filter(|n| !self.kspace_keys.iter().any(|k| k == n))
            .collect();
        if !stray.is_empty() {
            return Err(Error::Value(format!(
                "{NAME} would leave {} in the old pose; declare them in kspace_keys or drop them \
                 from the subject.",
                pyrepr::list(&stray)
            )));
        }
        let dt = s.image(MAPS)?.data().dtype();
        if !dt.is_complex() {
            return Err(Error::Value(format!(
                "subject['{MAPS}'] must be complex coil maps, got torch.{}.",
                dt.name()
            )));
        }
        Ok(())
    }

    fn run<T: Real + FftReal>(
        &self,
        s: &mut Subject<'_>,
        ctx: &StageCtx,
        given: Option<&Given>,
    ) -> Result<Element> {
        let t = ctx.threads;
        let to_can = perm(TensorLayout::Tio, TensorLayout::Canonical, self.pe);
        let maps_can = permuted(s.image(MAPS)?.data(), &to_can, t)?;
        let (src, can) = key_canonical::<T>(s.image(&self.source_key)?.data(), self.pe, t)?;
        let same = |what: &str, got: &[usize]| -> Result<()> {
            if got != can {
                return Err(Error::Value(format!(
                    "{NAME} on the plane needs {what} of the source's canonical shape {can:?}, \
                     got {got:?} (the owner would broadcast a singleton dimension)"
                )));
            }
            Ok(())
        };
        same(MAPS, maps_can.shape())?;
        let [d, c, p, r] = can;
        let mut img = src;
        fft2c(&mut img, (p, r, 1), Dir::Inverse, t)?;
        let maps_t = complex_as::<T>(&maps_can)?;
        let mut x = vec![Complex::new(T::ZERO, T::ZERO); d * p * r];
        let plane = (1, p * r, 1);
        sense_floor_threads(
            &img,
            &maps_t,
            (d, c, p * r),
            plane,
            SENSE_MIN_SUPPORT_FRAC,
            &mut x,
            t,
        )?;
        drop((img, maps_t));
        let el = self.element(s, ctx, given)?;
        let maps_aug = apply_element(&maps_can, el, t)?;
        // Widened to complex128 for the index map only: a gather, so narrowing back is exact.
        let wide: Vec<Complex<f64>> = (x.iter())
            .map(|z| Complex::new(<T as Real>::to_f64(z.re), <T as Real>::to_f64(z.im)))
            .collect();
        let x_aug = complex_as::<T>(&apply_element(&Array::owned(&[d, 1, p, r], wide)?, el, t)?)?;
        let s_aug = complex_as::<T>(&maps_aug)?;
        let chol_c = (self.chol.len() as f64).sqrt() as usize;
        for key in &self.kspace_keys {
            let data = s.image(key)?.data();
            let dtype = data.dtype();
            let (k, kc) = key_canonical::<T>(data, self.pe, t)?;
            same(key, &kc)?;
            let mask = support(&k, kc);
            drop(k);
            if c != chol_c {
                return Err(Error::Value(format!(
                    "coil dimension shape[-3]={c} does not match the covariance ({chol_c} coils). \
                     The R2R identity Sigma_z = Sigma_n holds per coil; mismatched coils mean the \
                     wrong noise model, not a broadcastable one. Serve the coils uncombined \
                     (data.coils.processing_mode: none)."
                )));
            }
            let w = self.noise(s, key, kc, t, given)?;
            let y = resimulate(
                &x_aug,
                &s_aug,
                &mask,
                &w,
                &self.chol,
                self.noise_scale,
                kc,
                t,
            )?;
            let mut out = key_tio(&y, kc, self.pe, dtype, t)?;
            out.canonical_nan();
            s.image_mut(key)?.replace_data(out)?;
        }
        let back = perm(TensorLayout::Canonical, TensorLayout::Tio, self.pe);
        set_coil_maps(s, MAPS, permuted(&maps_aug, &back, t)?, t)?;
        Ok(el)
    }
}

impl Stage for OperatorConsistent {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.checks(s)?;
        let given = super::operator_spec::replayed(ctx)?;
        let double = s.image(MAPS)?.data().dtype() == DType::C128
            || s.image(&self.source_key)?.data().dtype() == DType::F64;
        let el = if double {
            self.run::<f64>(s, ctx, given.as_ref())?
        } else {
            self.run::<f32>(s, ctx, given.as_ref())?
        };
        s.insert(
            STAMP_KEY.into(),
            Entry::Meta(Meta::Str(stamp(el, self.sigma))),
        );
        Ok(())
    }
}
