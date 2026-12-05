//! `ImageNormalizationTransform` (`data/transforms/normalization.py:1678`): every image-domain
//! key normalised by `normalize_tensor` through `kernels::norm` (`zscore`, `minmax`,
//! `quantile_scale` + `divide`, `stats::stacked_magnitude`), then the
//! `image_normalization_source` stamp. Keys: `IMAGE_KEYS`, case-insensitive, none containing
//! "kspace". A complex image is taken to its modulus first under z-score and min-max.
//!
//! Two owner behaviours are reproduced and named, never fixed here:
//! - [`ZeroStd::AddEps`]: `normalize_zscore` divides by `std + eps`, so a constant image becomes
//!   zeros (`ZNormalization` refuses instead: [`ZeroStd::Refuse`]).
//! - [`Magnitude::OwnerLayouts`]: `compute_magnitude`'s layout rules for a real image,
//!   `normalization.py:157-194`: `shape[1] == 2` pairs on axis 1 (a spatial axis of a
//!   `(C, H, W, S)` image when `H == 2`), else `shape[0] == 2` one pair, else an even `shape[0]`
//!   consecutive channel pairs, else `|x|`. [`Magnitude::Abs`] reads every real image as `|x|`.
//!
//! Parity: the percentile map and its quantile are bitwise; min-max is bitwise; z-score is within
//! 8 eps (float64 statistics, `kernels::norm`). Peak memory: one output and, for the percentile,
//! one magnitude array per image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::kernels::norm::stats::stacked_magnitude;
use super::super::super::kernels::norm::{divide, minmax, quantile_scale, zscore};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, put};
use num_complex::Complex;

const IMAGE_KEYS: [&str; 5] = ["input", "target", "image", "mri", "gt"];
pub const SOURCE_KEY: &str = "image_normalization_source";

#[derive(Clone, Copy, PartialEq)]
pub enum Strategy {
    None,
    Percentile {
        q: f64,
        eps: f64,
        out_range: (f64, f64),
        clamp: bool,
        min_scale: f64,
    },
    Zscore {
        eps: f64,
    },
    Minmax {
        out_range: (f64, f64),
        eps: f64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ZeroStd {
    AddEps,
    Refuse,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Magnitude {
    OwnerLayouts,
    Abs,
}

pub struct ImageNormalization {
    pub strategy: Strategy,
    pub source: String,
    pub zero_std: ZeroStd,
    pub magnitude: Magnitude,
}

/// `compute_magnitude(x, eps)` of a real `x` of `shape`, flattened.
fn real_magnitude(
    x: &[f32],
    shape: &[usize],
    eps: f64,
    rule: Magnitude,
    t: usize,
) -> Result<Vec<f32>> {
    let n = x.len();
    let pairs = |pre: usize| -> Result<Vec<f32>> {
        let mut m = vec![0f32; n / 2];
        stacked_magnitude(x, pre, n / (2 * pre.max(1)), eps, &mut m, t)?;
        Ok(m)
    };
    match rule {
        Magnitude::OwnerLayouts if shape.len() >= 3 && shape[1] == 2 => pairs(shape[0]),
        Magnitude::OwnerLayouts if shape.len() >= 2 && shape[0] == 2 => pairs(1),
        Magnitude::OwnerLayouts
            if shape.len() >= 3 && shape[0].is_multiple_of(2) && shape[0] > 0 =>
        {
            pairs(shape[0] / 2)
        }
        _ => Ok(x.iter().map(|v| v.abs()).collect()),
    }
}

impl ImageNormalization {
    fn normalize(&self, x: &Array<'_>, t: usize) -> Result<Array<'static>> {
        let sh = x.shape().to_vec();
        let modulus = |x: &Array<'_>| -> Result<Vec<f32>> {
            let mut m = vec![0f32; x.len()];
            magnitude_threads(x.view::<Complex<f32>>()?, &mut m, t)?;
            Ok(m)
        };
        match (self.strategy, x.dtype()) {
            (Strategy::Zscore { eps }, d) => {
                let v = if d == DType::C64 {
                    modulus(x)?
                } else {
                    x.view::<f32>()?.to_vec()
                };
                let mut out = vec![0f32; v.len()];
                let e = (self.zero_std == ZeroStd::AddEps).then_some(eps);
                if zscore(&v, None, e, &mut out, t)?.is_none() {
                    out = v;
                }
                Array::owned(&sh, out)
            }
            (Strategy::Minmax { out_range, eps }, d) => {
                let v = if d == DType::C64 {
                    modulus(x)?
                } else {
                    x.view::<f32>()?.to_vec()
                };
                let mut out = vec![0f32; v.len()];
                minmax(&v, out_range, eps, &mut out, t)?;
                Array::owned(&sh, out)
            }
            (
                Strategy::Percentile {
                    q,
                    eps,
                    out_range,
                    clamp,
                    min_scale,
                },
                DType::F32,
            ) => {
                let v = x.view::<f32>()?;
                let m = real_magnitude(v, &sh, eps, self.magnitude, t)?;
                let scale = quantile_scale(&m, q, eps.max(min_scale), t)?;
                let mut out = vec![0f32; v.len()];
                divide(v, scale, false, out_range, clamp, true, &mut out, t)?;
                Array::owned(&sh, out)
            }
            (
                Strategy::Percentile {
                    q,
                    eps,
                    out_range,
                    clamp,
                    min_scale,
                },
                DType::C64,
            ) => {
                let m = modulus(x)?;
                let scale = quantile_scale(&m, q, eps.max(min_scale), t)?;
                let pairs: &[f32] = bytemuck_pairs(x.view::<Complex<f32>>()?);
                let mut out = vec![0f32; pairs.len()];
                divide(pairs, scale, true, out_range, clamp, true, &mut out, t)?;
                let z: Vec<Complex<f32>> = (out.as_chunks::<2>().0.iter())
                    .map(|&[re, im]| Complex::new(re, im))
                    .collect();
                Array::owned(&sh, z)
            }
            (_, d) => Err(Error::Type(format!(
                "image normalization reads float32 or complex64 images, not {}",
                d.name()
            ))),
        }
    }
}

/// A complex64 slice as its interleaved float32 pairs.
fn bytemuck_pairs(z: &[Complex<f32>]) -> &[f32] {
    // SAFETY: `Complex<f32>` is `repr(C)` of two `f32`, so the slice is `2 len` floats.
    unsafe { std::slice::from_raw_parts(z.as_ptr().cast::<f32>(), 2 * z.len()) }
}

impl Stage for ImageNormalization {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.strategy == Strategy::None {
            return Ok(());
        }
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| {
                let l = n.to_lowercase();
                !l.contains("kspace") && IMAGE_KEYS.contains(&l.as_str())
            })
            .collect();
        for name in names {
            let out = self.normalize(s.image(&name)?.data(), ctx.threads)?;
            put(s, &name, out)?;
        }
        s.insert(
            SOURCE_KEY.into(),
            Entry::Meta(Meta::Str(self.source.clone())),
        );
        Ok(())
    }
}
