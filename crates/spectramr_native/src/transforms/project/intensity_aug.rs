//! The intensity adapters of `data/transforms/intensity_augmentation.py` on every selected scalar
//! image, one draw per image: `RandomBrightness` (`x * f`), `RandomContrast`
//! (`(x - mean) * f + mean`) and `RandomRicianNoise` (`sqrt((x + s n_r)^2 + (s n_i)^2)`).
//!
//! Each product is torch's: the factor (a Python float) rounded to the image's float dtype, an
//! integer image lifted to float32, a complex one multiplied as `(re f - im 0, re 0 + im f)`. The
//! contrast mean is `kernels::math::reduce::mean` (float64 accumulation; torch cascades in
//! float32), the Rician square root is IEEE's (torch's float32 `sqrt` is not correctly rounded):
//! those two are tolerance parities. Draws: the owner's (`given`, parity) else the stage stream
//! (`RandomBrightness`, ...): a uniform factor per image; two normal fields per image.
//! Peak memory: one output image and, for the noise, two fields.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::reduce::mean;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Select, Stage, StageCtx, put};
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Brightness,
    Contrast,
}

pub struct ScaleAug {
    pub kind: Kind,
    pub range: (f64, f64),
    pub select: Select,
    /// The owner's factor per selected image (parity).
    pub given: Option<Vec<f64>>,
}

fn scaled<T: Real + PlaneElem>(
    v: &[T],
    sh: &[usize],
    f: f64,
    kind: Kind,
    t: usize,
) -> Result<Array<'static>> {
    let f = T::from_f64(f);
    let out = match kind {
        Kind::Brightness => v.iter().map(|&x| x * f).collect(),
        Kind::Contrast => {
            let m = mean(v, t)?;
            v.iter().map(|&x| (x - m) * f + m).collect()
        }
    };
    Array::owned(sh, out)
}

fn complex_scaled<T: Real + PlaneElem>(
    v: &[Complex<T>],
    sh: &[usize],
    f: f64,
) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let f = T::from_f64(f);
    let out = v
        .iter()
        .map(|z| Complex::new(z.re * f - z.im * T::ZERO, z.re * T::ZERO + z.im * f))
        .collect();
    Array::owned(sh, out)
}

/// torch's `ScalarType` name of an integer or bool dtype (`Short`, ...), as its errors print it.
pub(super) fn torch_int_name(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::Bool => "Bool",
        DType::U8 => "Byte",
        DType::I8 => "Char",
        DType::I16 => "Short",
        DType::U16 => "UInt16",
        DType::I32 => "Int",
        DType::I64 => "Long",
        _ => return None,
    })
}

fn lifted(x: &Array<'_>) -> Result<Option<Vec<f32>>> {
    let mut f = vec![0f32; x.len()];
    match x.dtype() {
        DType::U8 => cast_real(x.view::<u8>()?, &mut f)?,
        DType::I16 => cast_real(x.view::<i16>()?, &mut f)?,
        DType::U16 => cast_real(x.view::<u16>()?, &mut f)?,
        DType::I32 => cast_real(x.view::<i32>()?, &mut f)?,
        _ => return Ok(None),
    }
    Ok(Some(f))
}

impl Stage for ScaleAug {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let op = match self.kind {
            Kind::Brightness => "RandomBrightness",
            Kind::Contrast => "RandomContrast",
        };
        let (lo, hi) = self.range;
        for (k, name) in self.select.names(s, true).into_iter().enumerate() {
            let f = match &self.given {
                Some(g) => *g
                    .get(k)
                    .ok_or_else(|| Error::Value(format!("no given factor {k}")))?,
                None => ctx.uniform(op, 1, 0.0, 1.0)?[0] * (hi - lo) + lo,
            };
            let x = s.image(&name)?.data();
            let sh = x.shape().to_vec();
            let t = ctx.threads;
            let out = match (x.dtype(), self.kind) {
                (DType::F32, _) => scaled(x.view::<f32>()?, &sh, f, self.kind, t)?,
                (DType::F64, _) => scaled(x.view::<f64>()?, &sh, f, self.kind, t)?,
                (DType::C64, Kind::Brightness) => {
                    complex_scaled(x.view::<Complex<f32>>()?, &sh, f)?
                }
                (DType::C128, Kind::Brightness) => {
                    complex_scaled(x.view::<Complex<f64>>()?, &sh, f)?
                }
                (d, Kind::Contrast) if !d.is_complex() => {
                    return Err(Error::Runtime(format!(
                        "mean(): could not infer output dtype. Input dtype must be either a \
                         floating point or complex dtype. Got: {}",
                        torch_int_name(d).unwrap_or("?")
                    )));
                }
                (d, _) => match lifted(x)? {
                    Some(v) => scaled(&v, &sh, f, self.kind, t)?,
                    None => {
                        return Err(Error::Type(format!(
                            "{op} on the plane scales real images, not torch.{}",
                            d.name()
                        )));
                    }
                },
            };
            put(s, &name, out)?;
        }
        Ok(())
    }
}

/// Per-image `(n_r, n_i)` normal fields, flat.
pub type Fields = Vec<(Vec<f64>, Vec<f64>)>;

pub struct RicianNoise {
    pub sigma: f64,
    pub select: Select,
    /// The owner's `(n_r, n_i)` fields per selected image, flat (parity).
    pub given: Option<Fields>,
}

fn rician<T: Real + PlaneElem>(
    v: &[T],
    sh: &[usize],
    re: &[f64],
    im: &[f64],
    s: f64,
) -> Result<Array<'static>> {
    let s = T::from_f64(s);
    let out = v
        .iter()
        .zip(re.iter().zip(im))
        .map(|(&x, (&a, &b))| {
            let (r, i) = (T::from_f64(a) * s, T::from_f64(b) * s);
            let y = x + r;
            (y * y + i * i).sqrt()
        })
        .collect();
    Array::owned(sh, out)
}

impl Stage for RicianNoise {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.sigma == 0.0 {
            return Ok(());
        }
        for (k, name) in self.select.names(s, true).into_iter().enumerate() {
            let x = s.image(&name)?.data();
            let n = x.len();
            let (re, im) = match &self.given {
                Some(g) => g
                    .get(k)
                    .cloned()
                    .ok_or_else(|| Error::Value(format!("no given field {k}")))?,
                None => {
                    let st = ctx.stream("RandomRicianNoise")?;
                    let (mut a, mut b) = (vec![0f64; n], vec![0f64; n]);
                    st.fill_normal_f64(0, &mut a)?;
                    st.fill_normal_f64(n as u64, &mut b)?;
                    (a, b)
                }
            };
            if re.len() != n || im.len() != n {
                return Err(Error::Value(format!(
                    "given fields of {} for {n} voxels",
                    re.len()
                )));
            }
            let sh = x.shape().to_vec();
            let out = match x.dtype() {
                DType::F32 => rician(x.view::<f32>()?, &sh, &re, &im, self.sigma)?,
                DType::F64 => rician(x.view::<f64>()?, &sh, &re, &im, self.sigma)?,
                d => {
                    return Err(Error::Type(format!(
                        "RandomRicianNoise on the plane adds noise to float32 or float64 \
                         magnitude images, not torch.{}",
                        d.name()
                    )));
                }
            };
            put(s, &name, out)?;
        }
        Ok(())
    }
}
