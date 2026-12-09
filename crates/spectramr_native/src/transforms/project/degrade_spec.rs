//! The typed builds of the degrade-backed project stages, `DigitalTwinDegradation` and
//! `Sim2RankDegradationTransform`: the shell's `_plane_options` read into the kernels' `Opt`
//! values, and the owner's constructor checks the binding ran, with their classes and texts.

use super::super::super::core::meta::Meta;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::degrade::{self, Opt, Source, TwinPlan};
use super::super::super::sample::args::{Args, Opt as Option_, Spec, Ty};
use super::super::super::sample::layout::PeAxis;
use super::super::stage::StageSpec;
use super::checks::repr;
use super::digital_twin::{DigitalTwin, TAG};
use super::marker::maybe_int;
use super::sim2rank::{Sim2Rank, TAG as S2R};

type Refused<T> = std::result::Result<T, Refusal>;

/// One kwarg as the degrade kernels read it; anything else is the binding's `TypeError`.
pub(super) fn opt_of(name: &str, m: &Meta) -> Refused<Opt> {
    Ok(match m {
        Meta::None => Opt::Null,
        Meta::Str(s) => Opt::Str(s.clone()),
        Meta::Bool(b) => Opt::Bool(*b),
        Meta::Int(i) => Opt::Int(*i),
        Meta::Float(x) => Opt::Num(*x),
        Meta::List(v) | Meta::Tuple(v) => {
            Opt::List(v.iter().map(|e| opt_of(name, e)).collect::<Refused<_>>()?)
        }
        _ => {
            return Err(Refusal::owner(
                Class::Type,
                format!("option {name:?} must be a number, a string, a bool or None"),
            ));
        }
    })
}

/// A dict option read as named kwargs, in the dict's order.
pub(super) fn opts_of(a: &Args<'_>, k: &'static str) -> Refused<Vec<(String, Opt)>> {
    match a.value(k)? {
        Meta::Map(kv) => kv
            .iter()
            .map(|(n, v)| Ok((n.clone(), opt_of(n, v)?)))
            .collect(),
        _ => Err(a.wrong_value(k)),
    }
}

fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

/// `(stage, factor)` pairs of the shell's plan.
fn stages_of(a: &Args<'_>) -> Refused<Vec<(String, f64)>> {
    let pair = |m: &Meta| match m {
        Meta::List(p) | Meta::Tuple(p) => match p.as_slice() {
            [Meta::Str(s), Meta::Float(x)] => Some((s.clone(), *x)),
            [Meta::Str(s), Meta::Int(i)] => Some((s.clone(), *i as f64)),
            _ => None,
        },
        _ => None,
    };
    match a.value("plan_stages")? {
        Meta::List(v) | Meta::Tuple(v) => v
            .iter()
            .map(|m| pair(m).ok_or_else(|| a.wrong_value("plan_stages")))
            .collect(),
        _ => Err(a.wrong_value("plan_stages")),
    }
}

impl StageSpec for DigitalTwin {
    const SPEC: Spec = Spec {
        name: TAG,
        options: &[
            Option_::required("seeding", Ty::Text),
            Option_::required("degradation_only", Ty::Any),
            Option_::required("pe_axis", Ty::Text),
            Option_::required("plan_levels", Ty::Any),
            Option_::required("plan_stages", Ty::Any),
            Option_::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    /// The binding's checks in its order: seeding, markers off, the PE axis, then the plan.
    fn build(a: &Args<'_>) -> Refused<Self> {
        let seeding = a.text("seeding")?;
        if seeding != "per_sample" {
            return Err(value(format!(
                "DigitalTwinDegradation seeding={seeding:?} is not served on the plane; use \
                 'per_sample' (a pass index is not a plane draw key, and 'unseeded' is not \
                 reproducible)."
            )));
        }
        if !truthy(a.value("degradation_only")?) {
            return Err(value(
                "DigitalTwinDegradation degradation_only=False is not served on the plane: \
                 marker embedding and the coil-map RSS path are not ported."
                    .into(),
            ));
        }
        let pe_w = match a.text("pe_axis")? {
            "W" => true,
            "H" => false,
            other => {
                return Err(value(format!(
                    "DigitalTwinDegradation pe_axis must be 'W' or 'H', got {other:?}"
                )));
            }
        };
        let levels = opts_of(a, "plan_levels")?;
        Ok(DigitalTwin {
            pe_w,
            plan: TwinPlan {
                stages: stages_of(a)?,
                levels,
            },
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
}

impl StageSpec for Sim2Rank {
    const SPEC: Spec = Spec {
        name: S2R,
        options: &[
            Option_::required("axis", Ty::Text),
            Option_::required("theta", Ty::Any),
            Option_::required("phase_encode_axis", Ty::Int),
            Option_::required("source", Ty::Text),
            Option_::required("seeding", Ty::Text),
            Option_::required("axis_kwargs", Ty::Any),
            Option_::required("input_keys", Ty::Any),
            Option_::required("run_seed", Ty::Maybe(&Ty::Int)),
            Option_::required("parse_input", Ty::Any),
        ],
    };

    /// The binding's checks in its order: the `(source, axis)` name, seeding, `input_keys`, θ,
    /// the PE axis, then the axis kwargs.
    fn build(a: &Args<'_>) -> Refused<Self> {
        let source = Source::parse(a.text("source")?).map_err(Refusal::of_error)?;
        let axis = a.text("axis")?.to_owned();
        degrade::check_name(source, &axis).map_err(Refusal::of_error)?;
        let seeding = a.text("seeding")?;
        if seeding != "per_sample" {
            return Err(value(format!(
                "Sim2RankDegradationTransform seeding={seeding:?} is not served on the plane; use \
                 'per_sample' (the other seedings are not yet ported)."
            )));
        }
        let input_keys = a.value("input_keys")?;
        if truthy(input_keys) {
            return Err(value(format!(
                "Sim2RankDegradationTransform input_keys={} is not served on the plane yet (the \
                 subject-image inputs of the registry ops).",
                repr(input_keys)
            )));
        }
        let (lo, hi) = a.range("theta")?;
        if !(0.0 <= lo && lo <= hi && hi <= 1.0) {
            return Err(value(format!(
                "Sim2RankDegradationTransform: theta must be a value or a (lo, hi) range in [0, \
                 1]; got ({lo}, {hi})"
            )));
        }
        let pe = PeAxis::from_int(a.int("phase_encode_axis")?).map_err(Refusal::of_error)?;
        Ok(Sim2Rank {
            source,
            axis,
            theta: (lo, hi),
            pe_w: pe == PeAxis::W,
            options: opts_of(a, "axis_kwargs")?,
            run_seed: maybe_int(a, "run_seed")?,
            record: truthy(a.value("parse_input")?),
        })
    }
}

/// Python truthiness of a plain value.
pub(super) fn truthy(m: &Meta) -> bool {
    match m {
        Meta::None => false,
        Meta::Bool(b) => *b,
        Meta::Int(i) => *i != 0,
        Meta::Float(x) => *x != 0.0,
        Meta::Str(s) => !s.is_empty(),
        Meta::List(v) | Meta::Tuple(v) => !v.is_empty(),
        Meta::Map(kv) => !kv.is_empty(),
        _ => true,
    }
}
