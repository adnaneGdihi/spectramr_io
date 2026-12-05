//! `KSpaceNormalizationTransform` (`data/transforms/normalization.py:1192`): every k-space image
//! (a name containing "kspace", any case, or one of `KSPACE_KEYS`) divided by the reference
//! scale and, under `log_scaling`, log-compressed (`normalize_kspace_robust`, `:457`), through
//! `kernels::norm::{divide, map::log_rescale}` and [`ScaleSpec`](super::kspace_scale).
//!
//! The reference is `select_reference` (`:968`): under `target`, `kspace`, `target`, `input` in
//! that order, else the first image that is neither `kspace_source` nor `input_measured`; under
//! `input`, `input_measured` when present, else `input`. `input_measured` is read for the scale
//! and removed. `kspace_source` takes its own scale. The stamps are the owner's: `kspace_scale`
//! a 0-d float32 tensor, then `kspace_log_scaled` and `kspace_normalized` booleans.
//! Data keep their dtype; float32 divided by the float32 scale, complex as torch divides it by a
//! real scalar (`kernels::norm::divide`). Peak memory: one output per image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::norm::divide;
use super::super::super::kernels::norm::map::log_rescale;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, put};
use super::kspace_scale::ScaleSpec;
use super::normalize::pairs_of;
use num_complex::Complex;

const KSPACE_KEYS: [&str; 11] = [
    "kspace",
    "kspace_sub",
    "kspace_full",
    "measured_kspace",
    "input",
    "input_alt",
    "heldout_a",
    "heldout_b",
    "target",
    "target_alt",
    "target_full_coil",
];
const TARGET_FIRST: [&str; 3] = ["kspace", "target", "input"];
const SOURCE: &str = "kspace_source";
const MEASURED: &str = "input_measured";

pub struct KSpaceNormalization {
    pub scale: ScaleSpec,
    /// `scale_reference == "input"`.
    pub input_reference: bool,
}

impl KSpaceNormalization {
    fn reference(&self, available: &[String]) -> Result<String> {
        let has = |k: &str| available.iter().any(|a| a == k);
        if self.input_reference {
            return match [MEASURED, "input"].into_iter().find(|k| has(k)) {
                Some(k) => Ok(k.to_string()),
                None => {
                    let mut sorted = available.to_vec();
                    sorted.sort();
                    Err(Error::Key(format!(
                        "[KSpaceNormalizationTransform] data.processing.kspace_scale_reference \
                         is 'input', but the subject carries no 'input' k-space image (k-space \
                         images: {}). Serve an input or declare kspace_scale_reference: target.",
                        pyrepr::list(&sorted)
                    )))
                }
            };
        }
        if let Some(k) = TARGET_FIRST.into_iter().find(|k| has(k)) {
            return Ok(k.to_string());
        }
        (available.iter())
            .find(|k| *k != SOURCE && *k != MEASURED)
            .cloned()
            .ok_or_else(|| {
                Error::Key(format!(
                    "no k-space image to measure the scale on in {}",
                    pyrepr::list(available)
                ))
            })
    }
}

/// `normalize_kspace_robust(x, scale=scale, log_scaling=log, channel_dim=0, eps=eps)`.
fn normalized<T: Real + PlaneElem>(
    x: &Array<'_>,
    scale: f32,
    log: bool,
    eps: f64,
    t: usize,
) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let complex = x.dtype().is_complex();
    let src: &[T] = if complex {
        pairs_of(x.view::<Complex<T>>()?)
    } else {
        x.view::<T>()?
    };
    let mut out = vec![T::ZERO; src.len()];
    divide(
        src,
        T::from_f64(f64::from(scale)),
        complex,
        (0.0, 1.0),
        false,
        false,
        &mut out,
        t,
    )?;
    if log {
        let sh = x.shape();
        let (pre, post) = if complex {
            (1, 0)
        } else if sh[0].is_multiple_of(2) {
            (sh[0] / 2, x.len() / sh[0])
        } else {
            return Err(Error::Value(format!(
                "_log_magnitude_rescale expects an even channel count for real-stacked complex \
                 data, got {} along dim 0.",
                sh[0]
            )));
        };
        let divided = out.clone();
        log_rescale(&divided, &mut out, pre, post, eps, None, t)?;
    }
    if complex {
        let z: Vec<Complex<T>> = (out.as_chunks::<2>().0.iter())
            .map(|&[re, im]| Complex::new(re, im))
            .collect();
        Array::owned(x.shape(), z)
    } else {
        Array::owned(x.shape(), out)
    }
}

impl Stage for KSpaceNormalization {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let t = ctx.threads;
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| {
                let l = n.to_lowercase();
                l.contains("kspace") || KSPACE_KEYS.contains(&l.as_str())
            })
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        let measured = s.contains(MEASURED);
        let mut available = names.clone();
        if measured {
            available.push(MEASURED.into());
        }
        let reference = self.reference(&available)?;
        let scale = self.scale.of(s.image(&reference)?.data(), t)?;
        if measured {
            s.remove(MEASURED)?;
        }
        s.insert_array("kspace_scale", Array::owned(&[], vec![scale])?, false);
        let log = self.scale.log_scaling;
        s.insert("kspace_log_scaled".into(), Entry::Meta(Meta::Bool(log)));
        s.insert("kspace_normalized".into(), Entry::Meta(Meta::Bool(true)));
        for name in &names {
            let x = s.image(name)?.data();
            let own = if name == SOURCE {
                self.scale.of(x, t)?
            } else {
                scale
            };
            let eps = self.scale.eps;
            let out = match x.dtype() {
                DType::F32 | DType::C64 => normalized::<f32>(x, own, log, eps, t)?,
                DType::F64 | DType::C128 => normalized::<f64>(x, own, log, eps, t)?,
                d => {
                    return Err(Error::Type(format!(
                        "k-space normalization on the plane divides float or complex images, \
                         not {}",
                        d.name()
                    )));
                }
            };
            put(s, name, out)?;
        }
        Ok(())
    }
}
