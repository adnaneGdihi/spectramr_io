//! `Flip`, `RandomFlip`, `Crop`, `Pad` and `CropOrPad` built from their shells' options. Axes
//! named by orientation, and a mask-centred `CropOrPad` the shell has not planned, refuse with
//! `Refusal::NeedsPython` so the chain mounts them as Python steps.
//! Peak memory: the options.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, number_of};
use super::super::super::sample::subject::Meta;
use super::crop_pad::{Crop, CropOrPad, Pad, PadSpec, Six};
use super::flip::{Flip, RandomFlip};
use super::{SELECT_OPTIONS, StageSpec, select_of};

/// The integer axes of `axes`; any other entry is the owner's to resolve in Python.
fn axes_of(a: &Args<'_>, kind: &str) -> Result<Vec<usize>, Refusal> {
    let (Meta::List(l) | Meta::Tuple(l)) = a.value("axes")? else {
        return Err(a.wrong_value("axes"));
    };
    l.iter()
        .map(|m| match m {
            Meta::Int(i) if *i >= 0 => Ok(*i as usize),
            _ => Err(Refusal::NeedsPython { kind: kind.into() }),
        })
        .collect()
}

fn six_of(m: &Meta) -> Option<Six> {
    let (Meta::List(l) | Meta::Tuple(l)) = m else {
        return None;
    };
    let v: Option<Vec<usize>> = l
        .iter()
        .map(|x| match x {
            Meta::Int(i) if *i >= 0 => Some(*i as usize),
            _ => None,
        })
        .collect();
    v?.try_into().ok()
}

fn bounds_of(a: &Args<'_>) -> Result<Six, Refusal> {
    let v = a.ints("bounds")?;
    v.iter()
        .map(|&i| usize::try_from(i).ok())
        .collect::<Option<Vec<_>>>()
        .and_then(|v| v.try_into().ok())
        .ok_or_else(|| a.wrong_value("bounds"))
}

fn pad_spec_of(a: &Args<'_>) -> Result<PadSpec, Refusal> {
    Ok(match a.value("padding_mode")? {
        Meta::Str(s) => PadSpec::Named(s.clone()),
        Meta::Map(_) => PadSpec::Callable,
        m => match (m, number_of(m)) {
            (Meta::Bool(b), _) => PadSpec::Number(f64::from(u8::from(*b))),
            (_, Some(x)) => PadSpec::Number(x),
            _ => {
                return Err(Refusal::owner(
                    Class::Type,
                    format!(
                        "padding mode must be a name or a number, got {}",
                        super::super::project::checks::repr(m)
                    ),
                ));
            }
        },
    })
}

impl StageSpec for Flip {
    const SPEC: Spec = Spec {
        name: "Flip",
        options: &[
            Opt::required("axes", Ty::Any),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(Flip {
            axes: axes_of(a, "Flip")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomFlip {
    const SPEC: Spec = Spec {
        name: "RandomFlip",
        options: &[
            Opt::required("axes", Ty::Any),
            Opt::required("flip_probability", Ty::Number),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(RandomFlip {
            axes: axes_of(a, "RandomFlip")?,
            flip_probability: a.number("flip_probability")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for Crop {
    const SPEC: Spec = Spec {
        name: "Crop",
        options: &[
            Opt::required("bounds", Ty::Ints),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(Crop {
            bounds: bounds_of(a)?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for Pad {
    const SPEC: Spec = Spec {
        name: "Pad",
        options: &[
            Opt::required("bounds", Ty::Ints),
            Opt::required("padding_mode", Ty::Any),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(Pad {
            bounds: bounds_of(a)?,
            mode: pad_spec_of(a)?,
            select: select_of(a)?,
        })
    }
}

fn target_of(a: &Args<'_>) -> Result<[Option<f64>; 3], Refusal> {
    match a.value("target")? {
        Meta::None => Ok([None; 3]),
        Meta::List(l) | Meta::Tuple(l) if l.len() == 3 => {
            let at = |i: usize| match &l[i] {
                Meta::None => Ok(None),
                m => number_of(m)
                    .map(Some)
                    .ok_or_else(|| a.wrong_value("target")),
            };
            Ok([at(0)?, at(1)?, at(2)?])
        }
        _ => Err(a.wrong_value("target")),
    }
}

/// `(padding, cropping)`, each a six-number bound or None.
type Placement = (Option<Six>, Option<Six>);

fn plan_of(a: &Args<'_>) -> Result<Option<Placement>, Refusal> {
    let one = |m: &Meta| match m {
        Meta::None => Ok(None),
        m => six_of(m).map(Some).ok_or_else(|| a.wrong_value("plan")),
    };
    match a.optional("plan")? {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::List(l) | Meta::Tuple(l)) if l.len() == 2 => {
            Ok(Some((one(&l[0])?, one(&l[1])?)))
        }
        Some(_) => Err(a.wrong_value("plan")),
    }
}

impl StageSpec for CropOrPad {
    const SPEC: Spec = Spec {
        name: "CropOrPad",
        options: &[
            Opt::required("target", Ty::Any),
            Opt::required("units", Ty::Text),
            Opt::required("only_crop", Ty::Bool),
            Opt::required("only_pad", Ty::Bool),
            Opt::required("location", Ty::Text),
            Opt::required("padding_mode", Ty::Any),
            Opt::required("mask_name", Ty::Any),
            Opt::any("plan"),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let fixed = plan_of(a)?;
        let masked = !matches!(a.value("mask_name")?, Meta::None);
        if fixed.is_none() && masked {
            return Err(Refusal::NeedsPython {
                kind: "CropOrPad".into(),
            });
        }
        Ok(CropOrPad {
            target: target_of(a)?,
            units: a.text("units")?.to_owned(),
            only_crop: a.flag("only_crop")?,
            only_pad: a.flag("only_pad")?,
            random: a.text("location")? == "random",
            pad: Pad {
                bounds: [0; 6],
                mode: pad_spec_of(a)?,
                select: select_of(a)?,
            },
            fixed,
            record: a.flag("record")?,
        })
    }
}

#[cfg(test)]
#[path = "spatial_spec_tests.rs"]
mod tests;
