//! The intensity adapters of `data/transforms/intensity_augmentation.py` on every selected scalar
//! image, one draw per image: `RandomBrightness` (`x * f`), `RandomContrast`
//! (`(x - mean) * f + mean`) and `RandomRicianNoise` (`sqrt((x + s n_r)^2 + (s n_i)^2)`).
//!
//! Each product is torch's: the factor (a Python float) rounded to the image's float dtype, an
//! integer image lifted to float32, a complex one multiplied as `(re f - im 0, re 0 + im f)`. The
//! contrast mean is `kernels::math::reduce::mean` (float64 accumulation; torch cascades in
//! float32), the Rician square root is IEEE's (torch's float32 `sqrt` is not correctly rounded):
//! those two are tolerance parities. Draws: the stage stream (`RandomBrightness`, ...), a uniform
//! factor per image and two normal fields per image, one counter draw per image; or the values a
//! caller replays for every selected image (`factors`, `fields`), which stand for those draws.
//! Built from the shells' `_plane_options`. Peak memory: one output image and two fields.
//! `RandomRicianNoise` is `intensity_rician`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::mul_real;
use super::super::super::kernels::math::reduce::mean;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::subject::Subject;
use super::super::stage::{
    Drawn, ItemDesc, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, put_computed,
    select_of,
};
use num_complex::Complex;

pub use super::intensity_rician::{Fields, RicianNoise};

const BRIGHTNESS_OPTIONS: [Opt; 3] = [
    Opt::required("brightness_range", Ty::Any),
    SELECT_OPTIONS[0],
    SELECT_OPTIONS[1],
];

const CONTRAST_OPTIONS: [Opt; 3] = [
    Opt::required("contrast_range", Ty::Any),
    SELECT_OPTIONS[0],
    SELECT_OPTIONS[1],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Brightness,
    Contrast,
}

pub struct ScaleAug {
    pub kind: Kind,
    pub range: (f64, f64),
    pub select: Select,
}

/// `RandomBrightness`'s stage; `RandomContrast` is the same stage with its own spec.
pub struct Brightness(pub ScaleAug);
pub struct Contrast(pub ScaleAug);

impl Stage for Brightness {
    fn planned(&self) -> Planned {
        self.0.planned()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        self.0.draw(item, ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.0.apply(s, ctx)
    }
}

impl Stage for Contrast {
    fn planned(&self) -> Planned {
        self.0.planned()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        self.0.draw(item, ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.0.apply(s, ctx)
    }
}

impl StageSpec for Brightness {
    const SPEC: Spec = Spec {
        name: "RandomBrightness",
        options: &BRIGHTNESS_OPTIONS,
    };
    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let range = a.range("brightness_range")?;
        let select = select_of(a)?;
        Ok(Brightness(ScaleAug {
            kind: Kind::Brightness,
            range,
            select,
        }))
    }
}

impl StageSpec for Contrast {
    const SPEC: Spec = Spec {
        name: "RandomContrast",
        options: &CONTRAST_OPTIONS,
    };
    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let range = a.range("contrast_range")?;
        let select = select_of(a)?;
        Ok(Contrast(ScaleAug {
            kind: Kind::Contrast,
            range,
            select,
        }))
    }
}

/// A replayed per-image value list, `n` long.
pub(super) fn per_image<T>(v: Option<Vec<T>>, n: usize, what: &str) -> Result<Option<Vec<T>>> {
    match v {
        Some(v) if v.len() != n => Err(Error::Value(format!(
            "{} replayed {what} for {n} selected images",
            v.len()
        ))),
        v => Ok(v),
    }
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
    let out = v.iter().map(|&z| mul_real(z, f)).collect();
    Array::owned(sh, out)
}

/// torch's `ScalarType` name of an integer or bool dtype (`Short`, ...), as its errors print it.
pub(crate) fn torch_int_name(d: DType) -> Option<&'static str> {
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

impl ScaleAug {
    fn op(&self) -> &'static str {
        match self.kind {
            Kind::Brightness => "RandomBrightness",
            Kind::Contrast => "RandomContrast",
        }
    }
}

impl Stage for ScaleAug {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        let mut seeds = Vec::new();
        for name in item.names(&self.select, true) {
            seeds.push((name, ctx.seed(self.op())?));
        }
        Ok(if seeds.is_empty() {
            Drawn::Skip
        } else {
            Drawn::Seeds(seeds)
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let op = self.op();
        let (lo, hi) = self.range;
        let names = self.select.names(s, true);
        let n = names.len();
        let given = per_image(
            ctx.replayed_as::<Vec<f64>>(op, "factors", n as u64)?,
            n,
            "factors",
        )?;
        for (k, name) in names.into_iter().enumerate() {
            let f = match &given {
                Some(g) => g[k],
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
            put_computed(s, &name, out)?;
        }
        Ok(())
    }
}
