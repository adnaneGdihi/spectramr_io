//! `B0FromEcho`: `BartKspaceDataset._b0_map_from_echoes` (`data/datasets/bart_dataset.py`) as a head
//! stage of the radial BART source, mounted after `NufftAdjointRecon` and before the coil RSS.
//!
//! Reads `image_key`, the complex64 coil images `(C E, H, W, 1)` the adjoint wrote, coil-major
//! (channel `c E + e`, the owner's canonical role order), and the `[C, E]` layout the source hands
//! over in metadata `layout_key` (left in place for the coil stage). Writes `out_key` =
//! `angle(sum_c img[c, 1] conj(img[c, 0])) / (2 pi delta_te)` as `(1, H, W, 1)`, float32 then the
//! plan's float (`as_float`). `delta_te: None` is the owner's `b0_from_echo: false`: the stage
//! passes and writes nothing.
//!
//! The owner raises on a layout with leading roles other than coil and echo (a 5-D `permute`);
//! the plane serves one (file, slice, repetition) per item, where the owner's formula holds as
//! written (owner ruling 2026-12-09). Its B0 adjoint skips an `iterative` density compensation;
//! the route refuses that pairing, so the coil images here are the owner's.
//!
//! Equivalence: allclose (the coil sum is in channel order in complex64 as torch's `sum(dim=0)`;
//! `atan2` and the division may differ by an ulp). No threads. Peak memory: the output `4 H W`
//! bytes and its cast.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::Array;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx, StageSpec};
use num_complex::Complex;

pub const NAME: &str = "B0FromEcho";

/// The owner's schema text for a missing or non-positive echo spacing.
pub const DELTA_TE_TEXT: &str = "bart.b0_from_echo=true requires a positive delta_te (seconds); \
                                 absolute B0 in Hz cannot be derived without ΔTE.";

pub struct B0FromEcho {
    pub image_key: String,
    pub out_key: String,
    pub layout_key: String,
    pub delta_te: Option<f64>,
    pub plan: PrecisionPlan,
}

impl StageSpec for B0FromEcho {
    const SPEC: Spec = Spec {
        name: NAME,
        options: &[
            Opt::required("image_key", Ty::Text),
            Opt::required("out_key", Ty::Text),
            Opt::required("layout_key", Ty::Text),
            Opt::required("delta_te", Ty::Maybe(&Ty::Number)),
            Opt::required("precision_mode", Ty::Text),
            Opt::optional("compute", Ty::Maybe(&Ty::Text)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let delta_te = match a.value("delta_te")? {
            Meta::None => None,
            Meta::Float(f) => Some(*f),
            Meta::Int(i) => Some(*i as f64),
            _ => return Err(a.wrong_value("delta_te")),
        };
        if delta_te.is_some_and(|d| !(d.is_finite() && d > 0.0)) {
            return Err(Refusal::owner(Class::Value, DELTA_TE_TEXT));
        }
        let compute = match a.optional("compute")? {
            None | Some(Meta::None) => None,
            Some(Meta::Str(n)) => Some(n.as_str()),
            Some(_) => return Err(a.wrong_value("compute")),
        };
        let plan =
            PrecisionPlan::named(a.text("precision_mode")?, compute).map_err(Refusal::of_error)?;
        Ok(B0FromEcho {
            image_key: a.text("image_key")?.to_owned(),
            out_key: a.text("out_key")?.to_owned(),
            layout_key: a.text("layout_key")?.to_owned(),
            delta_te,
            plan,
        })
    }
}

/// `[C, E]` from the handed layout: two positive sizes.
fn layout(s: &Subject<'_>, key: &str) -> Result<(usize, usize)> {
    layout_of(
        match s.get(key) {
            Some(Entry::Meta(m)) => Some(m),
            _ => None,
        },
        key,
    )
}

/// `[C, E]` from a served layout entry (`None`: absent); one owner for the host and the device.
pub fn layout_of(got: Option<&Meta>, key: &str) -> Result<(usize, usize)> {
    let bad = || Error::Value(format!("{NAME}: {key:?} holds no [coil, echo] layout"));
    let Some(Meta::List(l) | Meta::Tuple(l)) = got else {
        return Err(bad());
    };
    let size = |m: &Meta| match m {
        Meta::Int(i) if *i > 0 => usize::try_from(*i).ok(),
        _ => None,
    };
    match l.as_slice() {
        [c, e] => Ok((size(c).ok_or_else(bad)?, size(e).ok_or_else(bad)?)),
        _ => Err(bad()),
    }
}

/// The B0 map in Hz, float32, of coil-major images `z` (`coils x echoes` planes of `hw`).
pub fn b0_map(z: &[Complex<f32>], coils: usize, echoes: usize, hw: usize, dte: f64) -> Vec<f32> {
    let div = (2.0 * std::f64::consts::PI * dte) as f32;
    (0..hw)
        .map(|p| {
            let mut cross = Complex::new(0.0f32, 0.0);
            for c in 0..coils {
                let e0 = z[c * echoes * hw + p];
                let e1 = z[(c * echoes + 1) * hw + p];
                cross += e1 * e0.conj();
            }
            cross.im.atan2(cross.re) / div
        })
        .collect()
}

impl B0FromEcho {
    fn cast(&self, shape: &[usize], mut b0: Vec<f32>) -> Result<Array<'static>> {
        b0.iter_mut()
            .for_each(|v| *v = crate::kernels::math::canon::canon(*v));
        match self.plan.as_float(DType::F32)? {
            DType::F32 => Array::owned(shape, b0),
            DType::F64 => Array::owned(shape, b0.into_iter().map(f64::from).collect()),
            DType::F16 => {
                let mut out = Array::zeros_of(DType::F16, shape)?;
                cast_real(&b0, out.view_mut::<F16>()?)?;
                Ok(out)
            }
            d => Err(Error::Type(format!(
                "{NAME}: no float32 map as {}",
                d.name()
            ))),
        }
    }
}

impl Stage for B0FromEcho {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let Some(dte) = self.delta_te else {
            return Ok(());
        };
        let (coils, echoes) = layout(s, &self.layout_key)?;
        if echoes < 2 {
            return Err(Error::Value(format!(
                "bart.b0_from_echo requires >= 2 echoes; got {echoes} along the 'echo' axis."
            )));
        }
        let x = s.image(&self.image_key)?.data();
        if x.dtype() != DType::C64 {
            return Err(Error::Type(format!(
                "{NAME}: {:?} must hold the adjoint's complex64 coil images, got {}",
                self.image_key,
                x.dtype().name()
            )));
        }
        let &[n, h, w, one] = x.shape() else {
            return Err(Error::Value(format!(
                "{NAME}: {:?} is not 4-D",
                self.image_key
            )));
        };
        let want = coils.checked_mul(echoes);
        if one != 1 || want != Some(n) {
            return Err(Error::Value(format!(
                "{NAME}: {:?} has shape {:?}; the layout [{coils}, {echoes}] needs ({}, H, W, 1)",
                self.image_key,
                x.shape(),
                want.map_or_else(|| "overflow".to_owned(), |v| v.to_string())
            )));
        }
        let b0 = b0_map(x.view::<Complex<f32>>()?, coils, echoes, h * w, dte);
        let out = self.cast(&[1, h, w, 1], b0)?;
        let image = Image::new(out, None, Kind::Scalar, Domain::Image)?;
        s.insert(self.out_key.clone(), Entry::Image(image));
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_b0_from_echo.rs"]
mod tests;
