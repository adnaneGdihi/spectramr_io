//! The [`EspiritSensitivity`] stage's run: source selection, the cache, the owner's ACS refusals
//! (`coil_sensitivity.py:714-735`), the per-slice estimate and the stamps.

use super::super::super::coils::espirit::{Espirit, espirit_threads};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use super::espirit_stage::{EspiritSensitivity, IDENTITY, Key, py_str};
use num_complex::{Complex, Complex32};
use std::ops::Range;

/// `espirit_acs_window` along one axis of `n`.
fn window(n: usize, acs: usize) -> Range<usize> {
    let a = acs.min(n);
    let start = n / 2 - a / 2;
    start..start + a
}

impl EspiritSensitivity {
    fn refuse_acs(&self, c: usize, (h, w): (usize, usize), (ah, aw): (usize, usize)) -> Result<()> {
        let k = self.kernel_size;
        if ah < k || aw < k {
            return Err(Error::Value(format!(
                "ESPIRiT ACS region ({ah}x{aw}) must be >= kernel_size ({k}) in both dimensions; \
                 increase acs_size or reduce kernel_size."
            )));
        }
        let (patches, unknowns) = ((ah - k + 1) * (aw - k + 1), k * k * c);
        if patches < unknowns {
            let side = k - 1 + (1.5 * unknowns as f64).sqrt().ceil() as usize;
            let viable = side.min(h.min(w));
            return Err(Error::Value(format!(
                "ESPIRiT calibration is rank-deficient: {patches} ACS patches ({ah}x{aw}, kernel \
                 {k}) < {unknowns} unknowns (kernel²·coils = {k}²·{c}). Reduce kernel_size or \
                 raise acs_size to at least {viable} (espirit_min_acs_size for {c} coils at \
                 kernel {k}). Only widen the ACS over a FULLY SAMPLED region -- growing it past \
                 an undersampling mask pulls zero-filled lines into the calibration."
            )));
        }
        Ok(())
    }

    /// `(C, H, W, D)` maps of the `(D, C, H, W)` slices, in the source's complex width.
    fn estimate(
        &self,
        z: &[Complex32],
        dims: [usize; 4],
        wide: bool,
        t: usize,
    ) -> Result<Array<'static>> {
        let [d, c, h, w] = dims;
        let (rows, cols) = (window(h, self.acs_size), window(w, self.acs_size));
        self.refuse_acs(c, (h, w), (rows.len(), cols.len()))?;
        let e = Espirit {
            kernel_size: self.kernel_size,
            sigma_threshold: 0.02,
            eigen_threshold: self.eigen_threshold,
            phase_ref_coil: 0,
            max_n_keep: None,
        };
        let mut m = vec![Complex32::default(); z.len()];
        for (zi, mi) in z.chunks_exact(c * h * w).zip(m.chunks_exact_mut(c * h * w)) {
            espirit_threads(zi, (c, h, w), rows.clone(), cols.clone(), &e, mi, t)?;
        }
        let mut out = m.clone();
        permute_threads(&m, &[d, c, h, w], &[1, 2, 3, 0], &mut out, t)?;
        if wide {
            let z64 = out
                .iter()
                .map(|z| Complex::new(f64::from(z.re), f64::from(z.im)));
            return Array::owned(&[c, h, w, d], z64.collect::<Vec<_>>());
        }
        Array::owned(&[c, h, w, d], out)
    }
}

fn magnitude(maps: &Array<'_>, t: usize) -> Result<Array<'static>> {
    let sh = maps.shape();
    if maps.dtype() == DType::C128 {
        let mut m = vec![0f64; maps.len()];
        magnitude_threads(maps.view::<Complex<f64>>()?, &mut m, t)?;
        return Array::owned(sh, m);
    }
    let mut m = vec![0f32; maps.len()];
    magnitude_threads(maps.view::<Complex32>()?, &mut m, t)?;
    Array::owned(sh, m)
}

impl Stage for EspiritSensitivity {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let t = ctx.threads;
        let published = !matches!(
            s.get("coil_maps_source"),
            None | Some(Entry::Meta(Meta::None))
        );
        if published && s.contains("sensitivity_complex") {
            return self.check_published(s);
        }
        let Some(source) = self.keys.iter().find(|k| s.contains(k)).cloned() else {
            if !self.strict {
                return Ok(());
            }
            let mut keys: Vec<String> = s.keys().map(str::to_string).collect();
            keys.sort();
            return Err(Error::Value(format!(
                "espirit_sensitivity found no k-space to calibrate from (looked for {}, subject \
                 has {}). Returning the subject unchanged would leave a consumer's maps absent \
                 with no error, so this raises; pass strict=False to opt out deliberately.",
                pyrepr::list(&self.keys),
                pyrepr::list(&keys)
            )));
        };
        let img = s.image(&source)?;
        let (x, affine) = (img.data(), *img.affine());
        let sh = x.shape().to_vec();
        let (z, c, wide) = Self::slices(x, t)?;
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let (rows, cols) = (window(h, self.acs_size), window(w, self.acs_size));
        let (mut acs, mut acquired, mut total) = (Vec::new(), 0usize, 0usize);
        for plane in z.chunks_exact(h * w) {
            for row in plane.chunks_exact(w).skip(rows.start).take(rows.len()) {
                for v in &row[cols.clone()] {
                    acquired += usize::from(v.re != 0.0 || v.im != 0.0);
                    total += 1;
                    acs.extend_from_slice(&v.re.to_le_bytes());
                    acs.extend_from_slice(&v.im.to_le_bytes());
                }
            }
        }
        let key: Option<Key> = self.cache.as_ref().map(|_| {
            let id: Vec<String> = (IDENTITY.iter().filter(|n| s.contains(n)))
                .map(|n| format!("{n}={}", py_str(s.get(n))))
                .collect();
            (
                id.join("\u{1f}"),
                source.clone(),
                sh.clone(),
                x.dtype().name().to_string(),
                acs,
            )
        });
        let cached = match (&self.cache, &key) {
            (Some(cache), Some(k)) => cache.get(k)?,
            _ => None,
        };
        let maps = match cached {
            Some(a) => (*a).clone(),
            None => {
                let a = self.estimate(&z, [d, c, h, w], wide, t)?;
                if let (Some(cache), Some(k)) = (&self.cache, key) {
                    cache.store(k, a.clone())?;
                }
                a
            }
        };
        let sensitivity = magnitude(&maps, t)?;
        let fraction = acquired as f32 / total.max(1) as f32;
        s.insert(
            "espirit_calibration_source".into(),
            Entry::Meta(Meta::Str(source)),
        );
        s.insert_array(
            "espirit_acs_sampled_fraction",
            Array::owned(&[], vec![fraction])?,
            false,
        );
        let image = |a| Image::new(a, Some(affine), Kind::Scalar, Domain::Image).map(Entry::Image);
        s.insert("sensitivity_complex".into(), image(maps)?);
        s.insert("sensitivity".into(), image(sensitivity)?);
        Ok(())
    }
}
