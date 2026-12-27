//! `SVDCoilCompressionOnInput` (`data/transforms/svd_coil_compression.py`): per-slice bases
//! fitted on `input` (else `kspace`) and applied to every coil-carrying image, through
//! `coils::compress` (`fit_bases_threads`, `apply_bases_threads`) and `kernels::math::permute`
//! for the owner's `(C, H, W, S) -> (S, C, H, W)` slicing (skipped when `S == 1`).
//!
//! A virtual coil is defined up to a unit factor: `coils::compress` makes each basis vector's
//! first component real and positive, the owner returns LAPACK's. Outputs are equal up to one
//! phase (`svd`) or sign (`eigh`) per virtual coil and slice; the projector and the energy per
//! virtual coil are equal at float32 rounding. Real input is read as interleaved pairs when its
//! channel count is even (the owner's `_to_complex`), and refused when odd, with its message.
//! Peak memory: the sliced input and output (when `S > 1`), the bases and one output per image.

use super::super::super::coils::compress::{Solver, apply_bases_threads, fit_bases_threads};
use super::super::super::core::dtype::{DType, Sample};
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, put_computed};
use super::coils::MAPS;
use num_complex::Complex;
use std::borrow::Cow;

pub const STAMP_KEY: &str = "coil_compression";
const FIT_KEYS: [&str; 2] = ["input", "kspace"];
const PHYSICAL: [&str; 3] = [MAPS, "sensitivity", "noise_covariance"];
const RSS_COLLAPSED: &str = "target";

/// The declaration a compressed sample carries, and with `seen` (the fit image and its coils)
/// what the stage found on it.
pub fn stamp(k: usize, lines: Option<usize>, seen: Option<(&str, usize)>) -> String {
    let lines = lines.map_or("full_fov".to_string(), |l| l.to_string());
    let said = format!("svd_on_input;num_virtual_coils={k};calibration_lines={lines}");
    match seen {
        Some((fit, coils)) => format!(
            "{said};fit_key={fit};physical_coils={coils};identity={}",
            k >= coils
        ),
        None => said,
    }
}

pub struct SvdCompression {
    pub k: usize,
    pub lines: Option<usize>,
    pub solver: Solver,
    pub non_coil: Vec<String>,
    /// Stamp the fit image and its coils too.
    pub observed: bool,
}

/// `_slices`: `x` `(Ch, H, W, S)` as `(S, Ch, H, W)`; borrowed when `S == 1`.
fn slices<'a, E: Sample + Send + Sync>(x: &'a [E], sh: &[usize], t: usize) -> Result<Cow<'a, [E]>> {
    if sh[3] == 1 {
        return Ok(Cow::Borrowed(x));
    }
    let mut out = x.to_vec();
    permute_threads(x, sh, &[3, 0, 1, 2], &mut out, t)?;
    Ok(Cow::Owned(out))
}

/// `_unslice`: `y` `(S, K, H, W)` back to `(K, H, W, S)`.
fn unslice<E: Sample + Send + Sync>(y: Vec<E>, sliced: [usize; 4], t: usize) -> Result<Vec<E>> {
    if sliced[0] == 1 {
        return Ok(y);
    }
    let mut out = y.clone();
    permute_threads(&y, &sliced, &[1, 2, 3, 0], &mut out, t)?;
    Ok(out)
}

impl SvdCompression {
    fn run<T: Real + PlaneElem>(&self, s: &mut Subject<'_>, fit: &str, t: usize) -> Result<()>
    where
        Complex<T>: PlaneElem,
    {
        let data = s.image(fit)?.data();
        let sh = data.shape().to_vec();
        let dtype = data.dtype();
        let complex = dtype.is_complex();
        let c = if complex { sh[0] } else { sh[0] / 2 };
        let mut bases = vec![Complex::new(T::ZERO, T::ZERO); sh[3] * c * self.k];
        let shape = (sh[3], c, sh[1], sh[2]);
        if complex {
            let x = slices(data.view::<Complex<T>>()?, &sh, t)?;
            fit_bases_threads(
                Planes::Complex(&x),
                shape,
                self.k,
                self.lines,
                self.solver,
                &mut bases,
                t,
            )?;
        } else {
            let x = slices(data.view::<T>()?, &sh, t)?;
            fit_bases_threads(
                Planes::Pairs(&x),
                shape,
                self.k,
                self.lines,
                self.solver,
                &mut bases,
                t,
            )?;
        }
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| !self.non_coil.contains(n))
            .collect();
        for name in names {
            let x = s.image(&name)?.data();
            let xs = x.shape().to_vec();
            if name == RSS_COLLAPSED && xs.len() == 4 && xs[0] == 1 && sh[0] > 1 {
                continue;
            }
            if xs.len() == 4 && xs[0] == sh[0] && x.dtype() != dtype {
                return Err(Error::Type(format!(
                    "svd_coil_compression compresses images of the fit image's dtype ({}); \
                     '{name}' is {}",
                    dtype.name(),
                    x.dtype().name()
                )));
            }
            if xs.len() != 4 || xs[0] != sh[0] {
                let shown: Vec<f64> = xs.iter().map(|&d| d as f64).collect();
                return Err(Error::Value(format!(
                    "svd_coil_compression cannot compress '{name}': it has shape {}, not the {} \
                     channels of the fit image. Name it in NON_COIL_KEYS or PHYSICAL_COIL_KEYS if \
                     it is not coil data.",
                    pyrepr::tuple(&shown, true),
                    sh[0]
                )));
            }
            let n = xs[1] * xs[2];
            let per = if complex { 1 } else { 2 };
            let out_sh = [per * self.k, xs[1], xs[2], xs[3]];
            let sliced_out = [xs[3], per * self.k, xs[1], xs[2]];
            let out = if complex {
                let src = slices(x.view::<Complex<T>>()?, &xs, t)?;
                let mut y = vec![Complex::new(T::ZERO, T::ZERO); src.len() / c * self.k];
                apply_bases_threads(
                    Planes::Complex(&src),
                    (xs[3], c, n),
                    &bases,
                    self.k,
                    PlanesMut::Complex(&mut y),
                    t,
                )?;
                Array::owned(&out_sh, unslice(y, sliced_out, t)?)?
            } else {
                let src = slices(x.view::<T>()?, &xs, t)?;
                let mut y = vec![T::ZERO; src.len() / c * self.k];
                apply_bases_threads(
                    Planes::Pairs(&src),
                    (xs[3], c, n),
                    &bases,
                    self.k,
                    PlanesMut::Pairs(&mut y),
                    t,
                )?;
                Array::owned(&out_sh, unslice(y, sliced_out, t)?)?
            };
            put_computed(s, &name, out)?;
        }
        Ok(())
    }
}

impl Stage for SvdCompression {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        let Some(fit) = FIT_KEYS.into_iter().find(|k| s.contains(k)) else {
            return Err(Error::Value(format!(
                "svd_coil_compression fits its basis on one of ('input', 'kspace') and the \
                 subject has neither; present keys: {}.",
                pyrepr::list(&names)
            )));
        };
        let physical: Vec<String> = (PHYSICAL.iter().filter(|k| s.contains(k)))
            .map(|k| k.to_string())
            .collect();
        if !physical.is_empty() {
            return Err(Error::Value(format!(
                "svd_coil_compression found {}, which describe the physical coils and would not \
                 match the compressed array. A virtual-coil arm declares no coil maps \
                 (data.coil_maps_root, espirit_sensitivity).",
                pyrepr::list(&physical)
            )));
        }
        let data = s.image(fit)?.data();
        let sh = data.shape().to_vec();
        let complex = data.dtype().is_complex();
        let coils = if complex { sh[0] } else { sh[0] / 2 };
        if self.k < coils {
            if !complex && sh[0] % 2 != 0 {
                let shown: Vec<f64> = [sh[3], sh[0], sh[1], sh[2]]
                    .iter()
                    .map(|&d| d as f64)
                    .collect();
                return Err(Error::Value(format!(
                    "Unsupported tensor layout for coil compression: shape={}, dtype=torch.{}",
                    pyrepr::tuple(&shown, true),
                    data.dtype().name()
                )));
            }
            match data.dtype() {
                DType::C64 | DType::F32 => self.run::<f32>(s, fit, ctx.threads)?,
                DType::C128 | DType::F64 => self.run::<f64>(s, fit, ctx.threads)?,
                d => {
                    return Err(Error::Type(format!(
                        "svd_coil_compression needs float or complex data, not {}",
                        d.name()
                    )));
                }
            }
        }
        let said = stamp(self.k, self.lines, self.observed.then_some((fit, coils)));
        s.insert(STAMP_KEY.into(), Entry::Meta(Meta::Str(said)));
        Ok(())
    }
}
