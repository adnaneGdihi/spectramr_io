//! The two scalings a dataset owner applies at read, as stages a source declares at its head:
//!
//! - `FixedScale`: uint8 images divided by a constant into the plan's float (`load_grayscale_png`'s
//!   `/ 255`): in float64 when the plan holds float64, otherwise in float32 then cast once to the
//!   plan's float (`sample::cast`, the cast `held` makes), as NumPy's float16 loop rounds once.
//!   Absent keys are skipped (an optional role); a key of another dtype is refused.
//! - `UnitRange`: each named image min-max scaled to [0, 1] (`normalize_minmax(x, (0, 1),
//!   eps=1e-9)`, `kernels::norm::minmax`) when `units` is `normalized`, left as it is when
//!   `physical`; a float16 image is refused (torch's float16 min-max rounds per operation).
//!
//! Equivalence: bitwise against the sources that did this at read. Peak memory: one image and its
//! output at a time.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::norm::minmax;
use super::super::super::sample::Array;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::Subject;
use super::{ItemDesc, Planned, Stage, StageCtx, StageSpec, put};

pub struct FixedScale {
    pub(crate) keys: Vec<String>,
    pub(crate) divisor: f64,
    pub(crate) plan: PrecisionPlan,
}

impl StageSpec for FixedScale {
    const SPEC: Spec = Spec {
        name: "FixedScale",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("divisor", Ty::Float),
            Opt::required("precision", Ty::Text),
            Opt::required("compute", Ty::Maybe(&Ty::Text)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let divisor = a.float("divisor")?;
        if !(divisor.is_finite() && divisor > 0.0) {
            return Err(a.wrong_value("divisor"));
        }
        let compute = match a.value("compute")? {
            super::super::super::sample::Meta::None => None,
            _ => Some(a.text("compute")?),
        };
        // `PrecisionPlan::named` is the one reader of these two options, a source's included.
        let plan =
            PrecisionPlan::named(a.text("precision")?, compute).map_err(Refusal::of_error)?;
        Ok(FixedScale {
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            divisor,
            plan,
        })
    }
}

impl Stage for FixedScale {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for key in &self.keys {
            if !s.contains(key) {
                continue;
            }
            let x = s.image(key)?.data();
            if x.dtype() != DType::U8 {
                return Err(Error::Type(format!(
                    "FixedScale scales uint8 images; {key:?} holds {}",
                    x.dtype().name()
                )));
            }
            let to = self.plan.as_float(DType::U8)?;
            let (shape, v) = (x.shape().to_vec(), x.view::<u8>()?);
            let out = if to == DType::F64 {
                Array::owned(
                    &shape,
                    v.iter().map(|&b| f64::from(b) / self.divisor).collect(),
                )?
            } else {
                let d = self.divisor as f32;
                let f: Vec<f32> = v.iter().map(|&b| f32::from(b) / d).collect();
                match to {
                    DType::F32 => Array::owned(&shape, f)?,
                    DType::F16 => {
                        let mut out = Array::zeros_of(to, &shape)?;
                        cast_real(&f, out.view_mut::<F16>()?)?;
                        out
                    }
                    // `held`'s refusal, which the source raised before this stage existed.
                    d => {
                        return Err(Error::Type(format!(
                            "the dataset holds no float32 array as {}",
                            d.name()
                        )));
                    }
                }
            };
            put(s, key, out)?;
        }
        Ok(())
    }
}

pub struct UnitRange {
    keys: Vec<String>,
    normalized: bool,
}

impl UnitRange {
    /// Whether the stage maps each image onto [0, 1] (`units: normalized`).
    pub fn normalized(&self) -> bool {
        self.normalized
    }
}

impl StageSpec for UnitRange {
    const SPEC: Spec = Spec {
        name: "UnitRange",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("units", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let normalized = match a.text("units")? {
            "physical" => false,
            "normalized" => true,
            _ => return Err(a.wrong_value("units")),
        };
        Ok(UnitRange {
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            normalized,
        })
    }
}

impl Stage for UnitRange {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, _item: &ItemDesc<'_>) -> Vec<String> {
        if self.normalized {
            self.keys.clone()
        } else {
            Vec::new()
        }
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !self.normalized {
            return Ok(());
        }
        for key in &self.keys {
            let x = s.image(key)?.data();
            let mut out = Array::zeros_of(x.dtype(), x.shape())?;
            match x.dtype() {
                DType::F32 => {
                    minmax(
                        x.view::<f32>()?,
                        (0.0, 1.0),
                        1e-9,
                        out.view_mut()?,
                        ctx.threads,
                    )?;
                }
                DType::F64 => {
                    minmax(
                        x.view::<f64>()?,
                        (0.0, 1.0),
                        1e-9,
                        out.view_mut()?,
                        ctx.threads,
                    )?;
                }
                d => {
                    return Err(Error::Unsupported(format!(
                        "UnitRange: {key:?} is {}; torch's {} min-max rounds per operation",
                        d.name(),
                        d.name()
                    )));
                }
            }
            put(s, key, out)?;
        }
        Ok(())
    }
}
