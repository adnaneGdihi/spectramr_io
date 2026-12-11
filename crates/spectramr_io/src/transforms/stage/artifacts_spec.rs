//! How `Ghosting`, `RandomGhosting`, `Spike` and `RandomSpike` (`artifacts.rs`) are built from
//! their options. A named `RandomGhosting` axis is a Python step until the shell has checked the
//! orientation; then it is dropped before the draw, as the owner (and TorchIO) drop it, and no
//! integer axis left is refused naming the option. Peak memory: the options.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, count_of, number_of, rows_of};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::artifacts::{Ghosting, RandomGhosting, RandomSpike, Spike};
use super::{SELECT_OPTIONS, StageSpec, select_of};

fn restore_of(v: &Meta) -> Option<Option<f64>> {
    match v {
        Meta::None => Some(None),
        x => number_of(x).map(Some),
    }
}

/// `repr(tuple(axes))` of int and name axes.
fn axes_repr(l: &[Meta]) -> String {
    let items: Vec<String> = l.iter().filter_map(pyrepr::scalar_repr).collect();
    match items.as_slice() {
        [one] => format!("({one},)"),
        _ => format!("({})", items.join(", ")),
    }
}

impl StageSpec for RandomGhosting {
    const SPEC: Spec = Spec {
        name: "RandomGhosting",
        options: &[
            Opt::required("num_ghosts_range", Ty::Any),
            Opt::required("axes", Ty::Any),
            Opt::required("intensity_range", Ty::Any),
            Opt::required("restore", Ty::Any),
            Opt::required("record", Ty::Bool),
            Opt::any("orientation_checked"),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let axes = a.value("axes")?;
        let (Meta::List(l) | Meta::Tuple(l)) = axes else {
            return Err(a.wrong_value("axes"));
        };
        let mut ints = Vec::new();
        for x in l {
            match x {
                Meta::Int(i) => ints.push(u64::try_from(*i).map_err(|_| a.wrong_value("axes"))?),
                Meta::Str(_)
                    if a.optional("orientation_checked")?
                        .is_some_and(|c| *c != Meta::None) => {}
                Meta::Str(_) => {
                    return Err(Refusal::NeedsPython {
                        kind: Self::SPEC.name.into(),
                    });
                }
                _ => return Err(a.wrong_value("axes")),
            }
        }
        // The owner's own error here comes from torch internals; this one names the option.
        if ints.is_empty() {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "RandomGhosting: axes {} has no integer axis after named axes are dropped",
                    axes_repr(l)
                ),
            ));
        }
        let restore = match a.value("restore")? {
            Meta::None => None,
            _ => Some(a.range("restore")?),
        };
        Ok(RandomGhosting {
            num_ghosts: a.count_range("num_ghosts_range")?,
            axes: ints,
            intensity: a.range("intensity_range")?,
            restore,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for Ghosting {
    const SPEC: Spec = Spec {
        name: "Ghosting",
        options: &[
            Opt::required("num_ghosts", Ty::Any),
            Opt::required("axis", Ty::Any),
            Opt::required("intensity", Ty::Any),
            Opt::required("restore", Ty::Any),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Ghosting {
            num_ghosts: a.per_image("num_ghosts", Ty::Int, count_of)?,
            axis: a.per_image("axis", Ty::Int, count_of)?,
            intensity: a.per_image("intensity", Ty::Number, number_of)?,
            restore: a.per_image("restore", Ty::Any, restore_of)?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for Spike {
    const SPEC: Spec = Spec {
        name: "Spike",
        options: &[
            Opt::required("spikes_positions", Ty::Any),
            Opt::required("intensity", Ty::Any),
            Opt::required("invert", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Spike {
            positions: a.per_image("spikes_positions", Ty::Any, rows_of)?,
            intensity: a.per_image("intensity", Ty::Number, number_of)?,
            invert: a.flag("invert")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomSpike {
    const SPEC: Spec = Spec {
        name: "RandomSpike",
        options: &[
            Opt::required("num_spikes_range", Ty::Any),
            Opt::required("intensity_range", Ty::Any),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(RandomSpike {
            num_spikes: a.count_range("num_spikes_range")?,
            intensity: a.range("intensity_range")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

#[cfg(test)]
#[path = "artifacts_spec_tests.rs"]
mod tests;
