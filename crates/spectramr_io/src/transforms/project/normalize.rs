//! `ImageNormalizationTransform` (`data/transforms/normalization.py:1678`): every image-domain
//! key normalised by `normalize_tensor` through `kernels::norm` (`zscore`, `minmax`,
//! `quantile_scale` + `divide`, `stats::stacked_magnitude`), then the
//! `image_normalization_source` stamp. Keys: `IMAGE_KEYS`, case-insensitive, none containing
//! "kspace". A complex image is taken to its modulus first under z-score and min-max.
//!
//! Two owner behaviours are reproduced and named, never fixed here:
//! - [`ZeroStd::AddEps`]: `normalize_zscore` divides by `std + eps`, so a constant image becomes
//!   zeros; [`ZeroStd::Refuse`] raises on it, as `ZNormalization` does by default.
//! - [`Magnitude::OwnerLayouts`]: `compute_magnitude`'s layout rules for a real image,
//!   `normalization.py:157-194`: `shape[1] == 2` pairs on axis 1 (a spatial axis of a
//!   `(C, H, W, S)` image when `H == 2`), else `shape[0] == 2` one pair, else an even `shape[0]`
//!   consecutive channel pairs, else `|x|`. [`Magnitude::Abs`] reads every real image as `|x|`.
//!
//! float32/complex64 and float64/complex128 images are normalised in their precision; the
//! percentile is taken in float32 as the owner's `magnitude.flatten().float()` and widened.
//! A complex image under `clamp` raises as `torch.clamp` does on complex data.
//! Parity: min-max and the percentile of `|x|` are bitwise; paired real layouts within one float32
//! ulp of the magnitude (torch's CPU float32 `sqrt` is not correctly rounded); z-score within
//! 8 eps (float64 statistics, `kernels::norm`). Peak memory: one output and, for the percentile,
//! one magnitude array per image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::kernels::norm::stats::stacked_magnitude;
use super::super::super::kernels::norm::{divide, minmax, quantile_scale, zscore};
use super::super::super::kernels::select::order::Ordered;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{ItemDesc, Planned, Published, Stage, StageCtx, put_computed};
use num_complex::Complex;
use std::borrow::Cow;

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

impl ZeroStd {
    pub const NAMES: [(&str, ZeroStd); 2] =
        [("add_eps", ZeroStd::AddEps), ("refuse", ZeroStd::Refuse)];
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Magnitude {
    OwnerLayouts,
    Abs,
}

impl Magnitude {
    pub const NAMES: [(&str, Magnitude); 2] = [
        ("owner_layouts", Magnitude::OwnerLayouts),
        ("abs", Magnitude::Abs),
    ];

    /// The `(re, im)` pairs `compute_magnitude` reads in a real `shape`, or `None` for a plain
    /// abs. The one place its layout rule is written, for the host and the device.
    pub fn pairs(self, shape: &[usize]) -> Option<Pairs> {
        if self == Magnitude::Abs {
            return None;
        }
        let (pre, lead, rest) = match shape {
            [c, 2, rest @ ..] if !rest.is_empty() => (*c, vec![*c, 1], rest),
            [2, rest @ ..] if !rest.is_empty() => (1, vec![1], rest),
            [c, rest @ ..] if rest.len() >= 2 && c.is_multiple_of(2) && *c > 0 => {
                (c / 2, vec![c / 2, 1], rest)
            }
            _ => return None,
        };
        Some(Pairs {
            pre,
            post: shape.iter().product::<usize>() / (2 * pre.max(1)),
            shape: [&lead, rest].concat(),
        })
    }
}

/// Real data read as `(pre, 2, post)` pairs, and the shape its magnitude has.
pub struct Pairs {
    pub pre: usize,
    pub post: usize,
    pub shape: Vec<usize>,
}

pub struct ImageNormalization {
    pub strategy: Strategy,
    pub source: String,
    pub zero_std: ZeroStd,
    pub magnitude: Magnitude,
}

/// `compute_magnitude(x, eps)` of a real `x` of `shape`, flattened.
pub(super) fn real_magnitude<T: Real>(
    x: &[T],
    shape: &[usize],
    eps: f64,
    rule: Magnitude,
    t: usize,
) -> Result<Vec<T>> {
    let Some(p) = rule.pairs(shape) else {
        return Ok(x.iter().map(|v| v.abs()).collect());
    };
    let mut m = vec![T::ZERO; x.len() / 2];
    stacked_magnitude(x, p.pre, p.post, eps, &mut m, t)?;
    Ok(m)
}

/// `m` as float32 (the owner's `.float()`), moved without a copy when it already is.
pub(super) fn into_f32<T: Real>(m: Vec<T>) -> Vec<f32> {
    let any: Box<dyn std::any::Any> = Box::new(m);
    match any.downcast::<Vec<f32>>() {
        Ok(v) => *v,
        Err(any) => (any
            .downcast::<Vec<T>>()
            .map(|v| v.iter().map(|x| x.to_f64() as f32).collect()))
        .unwrap_or_default(),
    }
}

/// A complex slice as its interleaved real pairs.
pub(crate) fn pairs_of<T>(z: &[Complex<T>]) -> &[T] {
    // SAFETY: `Complex<T>` is `repr(C)` of two `T`, so the slice is `2 len` values of `T`.
    unsafe { std::slice::from_raw_parts(z.as_ptr().cast::<T>(), 2 * z.len()) }
}

/// [`pairs_of`], writable.
pub(crate) fn pairs_of_mut<T>(z: &mut [Complex<T>]) -> &mut [T] {
    // SAFETY: as `pairs_of`; the borrow of `z` is moved into the returned slice.
    unsafe { std::slice::from_raw_parts_mut(z.as_mut_ptr().cast::<T>(), 2 * z.len()) }
}

/// The refusal of a z-score under [`ZeroStd::Refuse`], on the host and in the device's status.
pub(crate) fn constant_image(name: &str) -> String {
    format!(
        "ImageNormalizationTransform: the standard deviation of image {name:?} is 0 and zero_std \
         is \"refuse\" (\"add_eps\" maps a constant image to zeros)"
    )
}

impl ImageNormalization {
    /// Whether a constant image raises: the z-score without its eps.
    pub(crate) fn refuses_constant(&self) -> bool {
        matches!(self.strategy, Strategy::Zscore { .. }) && self.zero_std == ZeroStd::Refuse
    }

    /// The dtype written for an image of `d`: the modulus is real, and torch clamps no complex
    /// data. The host checks an image by it and the device description declares its output by it.
    pub(crate) fn output_dtype(&self, d: DType) -> Result<DType> {
        match (self.strategy, d) {
            (Strategy::Percentile { clamp: true, .. }, d) if d.is_complex() => Err(
                Error::Unsupported("clamp is not supported for complex types".into()),
            ),
            (Strategy::Zscore { .. } | Strategy::Minmax { .. }, DType::C64) => Ok(DType::F32),
            (Strategy::Zscore { .. } | Strategy::Minmax { .. }, DType::C128) => Ok(DType::F64),
            _ => Ok(d),
        }
    }

    fn run<T: Real + Ordered + PlaneElem>(
        &self,
        name: &str,
        x: &Array<'_>,
        t: usize,
    ) -> Result<Array<'static>>
    where
        Complex<T>: PlaneElem,
    {
        let sh = x.shape().to_vec();
        let complex = x.dtype().is_complex();
        let modulus = || -> Result<Vec<T>> {
            let mut m = vec![T::ZERO; x.len()];
            magnitude_threads(x.view::<Complex<T>>()?, &mut m, t)?;
            Ok(m)
        };
        let real = || -> Result<Cow<'_, [T]>> {
            if complex {
                Ok(Cow::Owned(modulus()?))
            } else {
                Ok(Cow::Borrowed(x.view::<T>()?))
            }
        };
        match self.strategy {
            Strategy::None => Ok(x.clone().into_owned()),
            Strategy::Zscore { eps } => {
                let v = real()?;
                let mut out = vec![T::ZERO; v.len()];
                let e = (self.zero_std == ZeroStd::AddEps).then_some(eps);
                if zscore(&v, None, e, &mut out, t)?.is_none() {
                    return Err(Error::Runtime(constant_image(name)));
                }
                Array::owned(&sh, out)
            }
            Strategy::Minmax { out_range, eps } => {
                let v = real()?;
                let mut out = vec![T::ZERO; v.len()];
                minmax(&v, out_range, eps, &mut out, t)?;
                Array::owned(&sh, out)
            }
            Strategy::Percentile {
                q,
                eps,
                out_range,
                clamp,
                min_scale,
            } => {
                let m = if complex {
                    modulus()?
                } else {
                    real_magnitude(x.view::<T>()?, &sh, eps, self.magnitude, t)?
                };
                let scale = quantile_scale(&into_f32(m), q, eps.max(min_scale), t)?;
                let scale = T::from_f64(f64::from(scale));
                if complex {
                    let pairs = pairs_of(x.view::<Complex<T>>()?);
                    let mut z = vec![Complex::new(T::ZERO, T::ZERO); pairs.len() / 2];
                    let out = pairs_of_mut(&mut z);
                    divide(pairs, scale, true, out_range, clamp, true, out, t)?;
                    Array::owned(&sh, z)
                } else {
                    let v = x.view::<T>()?;
                    let mut out = vec![T::ZERO; v.len()];
                    divide(v, scale, false, out_range, clamp, true, &mut out, t)?;
                    Array::owned(&sh, out)
                }
            }
        }
    }

    fn normalize(&self, name: &str, x: &Array<'_>, t: usize) -> Result<Array<'static>> {
        self.output_dtype(x.dtype())?;
        match x.dtype() {
            DType::F32 | DType::C64 => self.run::<f32>(name, x, t),
            DType::F64 | DType::C128 => self.run::<f64>(name, x, t),
            d => Err(Error::Type(format!(
                "image normalization on the plane reads float or complex images, not {}",
                d.name()
            ))),
        }
    }
}

impl ImageNormalization {
    fn stamp(&self) -> Meta {
        Meta::Str(self.source.clone())
    }
}

impl Stage for ImageNormalization {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        let served = |n: &str| {
            let l = n.to_lowercase();
            !l.contains("kspace") && IMAGE_KEYS.contains(&l.as_str())
        };
        (item.0.iter())
            .filter(|i| self.strategy != Strategy::None && served(i.name))
            .map(|i| i.name.to_owned())
            .collect()
    }

    fn publish(&self, _item: &ItemDesc<'_>) -> Result<Published> {
        let entries = match self.strategy {
            Strategy::None => Vec::new(),
            _ => vec![(SOURCE_KEY.into(), self.stamp())],
        };
        Ok(Published {
            affines: Vec::new(),
            entries,
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.strategy == Strategy::None {
            return Ok(());
        }
        for name in self.images(&ItemDesc::of(s)) {
            let out = self.normalize(&name, s.image(&name)?.data(), ctx.threads)?;
            put_computed(s, &name, out)?;
        }
        s.insert(SOURCE_KEY.into(), Entry::Meta(self.stamp()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_declared_dtype_is_the_one_the_host_writes() {
        let range = (0.0, 1.0);
        let percentile = |clamp| Strategy::Percentile {
            q: 0.9,
            eps: 1e-8,
            out_range: range,
            clamp,
            min_scale: 1e-6,
        };
        let real = Array::owned(&[1, 2, 2], vec![1f32, 2., 3., 5.]).unwrap();
        let z: Vec<Complex<f32>> = (1..5).map(|i| Complex::new(i as f32, -1.0)).collect();
        let cplx = Array::owned(&[1, 2, 2], z).unwrap();
        for strategy in [
            Strategy::None,
            Strategy::Zscore { eps: 1e-8 },
            Strategy::Minmax {
                out_range: range,
                eps: 1e-8,
            },
            percentile(false),
            percentile(true),
        ] {
            let stage = ImageNormalization {
                strategy,
                source: "test".into(),
                zero_std: ZeroStd::AddEps,
                magnitude: Magnitude::OwnerLayouts,
            };
            for x in [&real, &cplx] {
                match (
                    stage.output_dtype(x.dtype()),
                    stage.normalize("input", x, 1),
                ) {
                    (Ok(d), Ok(out)) => assert_eq!(d, out.dtype()),
                    (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                    (a, b) => panic!("{a:?} against {:?}", b.map(|o| o.dtype())),
                }
            }
        }
    }

    #[test]
    fn the_pair_split_and_the_magnitude_shape_agree() {
        let of = |s: &[usize]| Magnitude::OwnerLayouts.pairs(s);
        for (shape, pre, mag) in [
            (&[3, 2, 4, 5][..], 3, &[3, 1, 4, 5][..]),
            (&[2, 4, 5, 6], 1, &[1, 4, 5, 6]),
            (&[2, 2], 1, &[1, 2]),
            (&[6, 4, 5], 3, &[3, 1, 4, 5]),
        ] {
            let p = of(shape).unwrap();
            assert_eq!((p.pre, &p.shape[..]), (pre, mag), "{shape:?}");
            let n: usize = shape.iter().product();
            assert_eq!(
                (2 * p.pre * p.post, 2 * mag.iter().product::<usize>()),
                (n, n)
            );
        }
        for shape in [&[3, 4, 5][..], &[4, 5], &[2], &[]] {
            assert!(of(shape).is_none(), "{shape:?}");
        }
        assert!(Magnitude::Abs.pairs(&[2, 4, 5]).is_none());
    }
}
