//! `ZNormalization` and `RescaleIntensity` built from their shells' options and the per-image
//! mask tensors a call carries as a resource. A shell with a masking method and no masks
//! refuses with `Refusal::NeedsPython` so the chain mounts it as a Python step.
//! Peak memory: the options; the masks are views.

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Meta;
use super::super::project::norm_spec::{rule_of, value_error};
use super::super::project::normalize::ZeroStd;
use super::filters::RescaleIntensity;
use super::intensity::ZNormalization;
use super::{SELECT_OPTIONS, StageSpec, select_of};

type Masks = Option<Vec<(String, Array<'static>)>>;

/// The mask tensors, or None when the shell has no masking method; a masking method without
/// tensors is the shell's to compute.
fn masks_of(a: &Args<'_>, kind: &str) -> Result<Masks, Refusal> {
    let masks = a.arrays("masks")?.map(<[_]>::to_vec);
    let masked = a.flag("masked")?;
    if masks.is_none() && masked {
        return Err(Refusal::NeedsPython { kind: kind.into() });
    }
    Ok(masks)
}

/// The `eps` of `zero_std = "add_eps"`; `None` under `"refuse"`, the default.
fn zero_std_eps(a: &Args<'_>) -> Result<Option<f64>, Refusal> {
    let zero_std = match a.optional("zero_std")? {
        None => ZeroStd::Refuse,
        Some(_) => rule_of(a, "zero_std", "zero_std", &ZeroStd::NAMES)?,
    };
    let given = a.optional("eps")?.is_some();
    match (zero_std, given) {
        (ZeroStd::Refuse, false) => Ok(None),
        (ZeroStd::AddEps, true) => {
            let eps = a.float("eps")?;
            // the kernels compute in float32, and the device reads a non-finite eps as "refuse"
            if (eps as f32).is_finite() && eps as f32 > 0.0 {
                Ok(Some(eps))
            } else {
                Err(value_error(format!(
                    "eps must be a positive float32, got {eps:?}"
                )))
            }
        }
        (ZeroStd::AddEps, false) => Err(value_error("zero_std \"add_eps\" needs eps")),
        (ZeroStd::Refuse, true) => Err(value_error("eps is read only with zero_std \"add_eps\"")),
    }
}

impl StageSpec for ZNormalization {
    const SPEC: Spec = Spec {
        name: "ZNormalization",
        options: &[
            Opt::optional("masks", Ty::Arrays),
            Opt::required("masked", Ty::Bool),
            Opt::optional("zero_std", Ty::Text),
            Opt::optional("eps", Ty::Float),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(ZNormalization {
            eps: zero_std_eps(a)?,
            masks: masks_of(a, "ZNormalization")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RescaleIntensity {
    const SPEC: Spec = Spec {
        name: "RescaleIntensity",
        options: &[
            Opt::required("percentiles", Ty::Any),
            Opt::required("out_min_max", Ty::Any),
            Opt::required("in_min_max", Ty::Any),
            Opt::optional("masks", Ty::Arrays),
            Opt::required("masked", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let (lo, hi) = a.range("percentiles")?;
        let in_min_max = match a.value("in_min_max")? {
            Meta::None => None,
            _ => Some(a.range("in_min_max")?),
        };
        Ok(RescaleIntensity {
            percentiles: [lo, hi],
            out_min_max: a.range("out_min_max")?,
            in_min_max,
            masks: masks_of(a, "RescaleIntensity")?,
            select: select_of(a)?,
        })
    }
}

#[cfg(test)]
#[path = "normalize_spec_tests.rs"]
mod tests;
