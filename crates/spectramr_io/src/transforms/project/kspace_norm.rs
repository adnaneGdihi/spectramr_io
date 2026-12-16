//! `KSpaceNormalizationTransform` (`data/transforms/normalization.py:1192`): every k-space image
//! (a name containing "kspace", any case, or one of `KSPACE_KEYS`) divided by the reference
//! scale and, under `log_scaling`, log-compressed (`normalize_kspace_robust`, `:457`), through
//! `kernels::norm::robust` and [`ScaleSpec`](super::kspace_scale).
//!
//! The reference is `select_reference` (`:968`): under `target`, `kspace`, `target`, `input` in
//! that order, else the first image that is not `kspace_source`; under `input`, `input`.
//! `kspace_source` takes its own scale. The stamps are the owner's: `kspace_scale`
//! a 0-d float32 tensor, then `kspace_log_scaled` and `kspace_normalized` booleans.
//! Data keep their dtype; float32 divided by the float32 scale, complex as torch divides it by a
//! real scalar (`kernels::norm::divide`). Peak memory per image: the output, one copy of it under
//! `log_scaling`, and one more for a complex image (rebuilt from its pairs); plus the scale's.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::norm::robust;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, put_computed};
use super::kspace_scale::ScaleSpec;
use super::normalize::{pairs_of, pairs_of_mut};
use num_complex::Complex;

pub(crate) const KSPACE_KEYS: [&str; 11] = [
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
pub(crate) const SOURCE: &str = "kspace_source";

pub struct KSpaceNormalization {
    pub scale: ScaleSpec,
    /// `scale_reference == "input"`.
    pub input_reference: bool,
}

impl KSpaceNormalization {
    pub(crate) fn reference(&self, available: &[String]) -> Result<String> {
        let has = |k: &str| available.iter().any(|a| a == k);
        if self.input_reference {
            if has("input") {
                return Ok("input".to_string());
            }
            let mut sorted = available.to_vec();
            sorted.sort();
            return Err(Error::Key(format!(
                "[KSpaceNormalizationTransform] data.processing.kspace_scale_reference \
                 is 'input', but the subject carries no 'input' k-space image (k-space \
                 images: {}). Serve an input or declare kspace_scale_reference: target.",
                pyrepr::list(&sorted)
            )));
        }
        if let Some(k) = TARGET_FIRST.into_iter().find(|k| has(k)) {
            return Ok(k.to_string());
        }
        (available.iter())
            .find(|k| *k != SOURCE)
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
pub(super) fn normalized<T: Real + PlaneElem>(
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
    let sh = x.shape();
    let log = match (log, complex) {
        (false, _) => None,
        (true, true) => Some((1, 0)),
        (true, false) if sh[0].is_multiple_of(2) && sh[0] > 0 => Some((sh[0] / 2, x.len() / sh[0])),
        (true, false) => {
            return Err(Error::Value(format!(
                "_log_magnitude_rescale expects an even channel count for real-stacked complex \
                 data, got {} along dim 0.",
                sh[0]
            )));
        }
    };
    let scale = T::from_f64(f64::from(scale));
    if complex {
        // Written through its pairs view, so the complex output is not rebuilt from a copy.
        let mut z = vec![Complex::new(T::ZERO, T::ZERO); src.len() / 2];
        robust(src, scale, complex, log, eps, pairs_of_mut(&mut z), t)?;
        Array::owned(x.shape(), z)
    } else {
        let mut out = vec![T::ZERO; src.len()];
        robust(src, scale, complex, log, eps, &mut out, t)?;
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
        let reference = self.reference(&names)?;
        let scale = self.scale.of(s.image(&reference)?.data(), t)?;
        let scale = crate::kernels::math::canon::canon(scale);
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
            put_computed(s, name, out)?;
        }
        Ok(())
    }
}
