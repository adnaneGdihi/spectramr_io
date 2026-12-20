//! The strategy and select dicts of `split_records`, parsed once into the `splits` types.
//!
//! The vocabulary is the ruled one. `kind`: `random | pre_split | leave_one_out`. A key a kind
//! does not read raises with the legal keys of that kind, the table in [`LEGAL`].

use super::super::core::names::{List, Names};
use super::super::splits::loo::{Axis, Dest, HeldOut, Knobs, LeaveOneOut};
use super::super::splits::presplit::PreSplit;
use super::super::splits::sitehold::SiteHold;
use super::super::splits::strategy::{Post, SplitStrategy};
use super::plane::{Params, err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyDict;

#[derive(Clone, Copy)]
enum Kind {
    Random,
    PreSplit,
    LeaveOneOut,
}

#[derive(Clone, Copy)]
enum By {
    Hints,
    Ids,
    Subjects,
    Indices,
}

/// Legal keys per kind (the `by` of a pre-split narrows them: `hints` reads neither list).
pub const LEGAL: &str = "legal keys: random: kind, val_fraction, test_fraction, group_by_identity; \
    pre_split: kind, by (hints | ids | subjects | indices), val, test (not for hints), test_sites, \
    train_sites (not both), allow_overlap (by indices only); \
    leave_one_out: kind, axis (site | subject | contrast), held_out or fold, val ('held' or a \
    fraction), test ('held' or a list, or absent), group_by_identity (with a val fraction), \
    train_values";

const KINDS: Names<Kind> = Names::parallel(
    &["random", "pre_split", "leave_one_out"],
    &[Kind::Random, Kind::PreSplit, Kind::LeaveOneOut],
    "unknown strategy kind {name:?}; expected one of {legal}",
    List::Brackets,
);
const BYS: Names<By> = Names::parallel(
    &["hints", "ids", "subjects", "indices"],
    &[By::Hints, By::Ids, By::Subjects, By::Indices],
    "unknown pre_split `by` {name:?}; expected one of {legal}",
    List::Brackets,
);
const AXES: Names<Axis> = Names::parallel(
    &["site", "subject", "contrast"],
    &[Axis::Site, Axis::Subject, Axis::Contrast],
    "unknown leave_one_out axis {name:?}; expected one of {legal}",
    List::Brackets,
);

pub enum Pre {
    Hints,
    Ids(Vec<PyBackedStr>, Vec<PyBackedStr>),
    Subjects(Vec<PyBackedStr>, Vec<PyBackedStr>),
    Indices(Vec<usize>, Vec<usize>, bool),
}

/// The parsed strategy, owning the strings it borrows from Python.
pub enum Parsed {
    Random(f64, f64, bool),
    /// A pre-split with the site lists of its `test_sites` and `train_sites`.
    Pre(Pre, Vec<PyBackedStr>, Vec<PyBackedStr>),
    Loo {
        knobs: Knobs,
        fold: Option<usize>,
        held: Vec<PyBackedStr>,
        test: Vec<PyBackedStr>,
        train: Vec<PyBackedStr>,
    },
}

fn bad(msg: &str) -> PyErr {
    PyValueError::new_err(msg.to_owned())
}

/// `val`: `'held'` or a fraction; `test`: `'held'`, a list of values or absent.
fn dest(p: &mut Params<'_, '_>) -> PyResult<(Dest, Vec<PyBackedStr>)> {
    let val: Bound<'_, PyAny> = p.req("val")?;
    let test: Option<Bound<'_, PyAny>> = p.opt("test")?;
    let test_held = test
        .as_ref()
        .is_some_and(|t| t.extract::<String>().is_ok_and(|s| s == "held"));
    if let Ok(s) = val.extract::<String>() {
        if s != "held" {
            return Err(bad("leave_one_out val must be 'held' or a fraction"));
        }
        if test_held {
            return Err(bad("val and test cannot both be 'held'"));
        }
        let list = test.map_or(Ok(vec![]), |t| t.extract())?;
        return Ok((Dest::HeldToVal, list));
    }
    if !test_held {
        return Err(bad(
            "a val fraction needs test: 'held' (the held-out value is the test side)",
        ));
    }
    let group_by_identity = p.req("group_by_identity")?;
    let val_fraction = val.extract::<f64>()?;
    Ok((
        Dest::HeldToTest {
            val_fraction,
            group_by_identity,
        },
        vec![],
    ))
}

pub fn parse(dict: &Bound<'_, PyDict>) -> PyResult<Parsed> {
    let mut p = Params::new(Some(dict));
    let kind = KINDS
        .parse(&p.req::<PyBackedStr>("kind")?)
        .map_err(|r| err(r.into()))?;
    let parsed = match kind {
        Kind::Random => Parsed::Random(
            p.req("val_fraction")?,
            p.req("test_fraction")?,
            p.req("group_by_identity")?,
        ),
        Kind::PreSplit => {
            let by = BYS
                .parse(&p.req::<PyBackedStr>("by")?)
                .map_err(|r| err(r.into()))?;
            let pre = match by {
                By::Hints => Pre::Hints,
                By::Ids => Pre::Ids(p.req("val")?, p.req("test")?),
                By::Subjects => Pre::Subjects(p.req("val")?, p.req("test")?),
                By::Indices => {
                    let overlap: Option<bool> = p.opt("allow_overlap")?;
                    Pre::Indices(p.req("val")?, p.req("test")?, overlap.unwrap_or(false))
                }
            };
            Parsed::Pre(
                pre,
                p.opt("test_sites")?.unwrap_or_default(),
                p.opt("train_sites")?.unwrap_or_default(),
            )
        }
        Kind::LeaveOneOut => {
            let axis = AXES
                .parse(&p.req::<PyBackedStr>("axis")?)
                .map_err(|r| err(r.into()))?;
            let fold: Option<usize> = p.opt("fold")?;
            let held: Option<Vec<PyBackedStr>> = p.opt("held_out")?;
            if fold.is_some() == held.is_some() {
                return Err(bad("name exactly one of held_out and fold"));
            }
            let (dest, test) = dest(&mut p)?;
            Parsed::Loo {
                knobs: Knobs { axis, dest },
                fold,
                held: held.unwrap_or_default(),
                test,
                train: p.opt("train_values")?.unwrap_or_default(),
            }
        }
    };
    p.done_listing(&format!("; {LEGAL}"))?;
    Ok(parsed)
}

pub(super) fn views(v: &[PyBackedStr]) -> Vec<&str> {
    v.iter().map(|s| &**s).collect()
}

impl Parsed {
    /// Runs `f` on the borrowed strategy.
    pub fn with<R>(&self, f: impl FnOnce(&SplitStrategy<'_>) -> R) -> R {
        match self {
            Parsed::Random(v, t, g) => f(&SplitStrategy::Random {
                val_fraction: *v,
                test_fraction: *t,
                group_by_identity: *g,
            }),
            Parsed::Pre(pre, test_sites, train_sites) => {
                let (test, train) = (views(test_sites), views(train_sites));
                let sites = SiteHold {
                    test: &test,
                    train: &train,
                };
                let pre = match pre {
                    Pre::Hints => PreSplit::Hints,
                    Pre::Ids(v, t) => PreSplit::Ids {
                        val: &views(v),
                        test: &views(t),
                    },
                    Pre::Subjects(v, t) => PreSplit::Subjects {
                        val: &views(v),
                        test: &views(t),
                    },
                    Pre::Indices(v, t, allow_overlap) => PreSplit::Indices {
                        val: v,
                        test: t,
                        allow_overlap: *allow_overlap,
                    },
                };
                f(&SplitStrategy::PreSplit(pre, sites))
            }
            Parsed::Loo {
                knobs,
                fold,
                held,
                test,
                train,
            } => {
                let held = views(held);
                f(&SplitStrategy::LeaveOneOut(LeaveOneOut {
                    knobs: *knobs,
                    held_out: fold.map_or(HeldOut::Values(&held), HeldOut::Fold),
                    test_values: &views(test),
                    train_values: &views(train),
                }))
            }
        }
    }
}

/// `select={few_shot: (n, seed), caps: {train, val, test}}`: the steps after the strategy.
pub fn select(dict: Option<&Bound<'_, PyDict>>) -> PyResult<Post> {
    let mut p = Params::new(dict);
    let few_shot = p.opt("few_shot")?;
    let caps: Option<Bound<'_, PyDict>> = p.opt("caps")?;
    p.done_listing("; legal keys: few_shot ((num_subjects, seed)), caps ({train, val, test})")?;
    let mut c = Params::new(caps.as_ref());
    let caps = [c.opt("train")?, c.opt("val")?, c.opt("test")?];
    c.done_listing("; legal keys: train, val, test")?;
    Ok(Post { few_shot, caps })
}
