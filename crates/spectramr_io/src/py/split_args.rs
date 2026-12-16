//! The strategy dict of `split`, parsed once: `kind` picks the shape, each shape reads its own
//! keys, and a key it does not read raises. Nothing here defaults a knob that changes a result.

use super::super::core::names::{List, Names};
use super::super::splits::loo::{Axis, HeldOut, LeaveOneOut, Role};
use super::super::splits::presplit::Pick;
use super::super::splits::site::Require;
use super::super::splits::strategy::SplitStrategy;
use super::plane::err;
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
const ROLES: Names<Role> = Names::parallel(
    &["val", "test"],
    &[Role::Val, Role::Test],
    "unknown leave_one_out role {name:?}; expected one of {legal}",
    List::Brackets,
);

struct Args<'a, 'py> {
    dict: &'a Bound<'py, PyDict>,
    read: Vec<String>,
}

impl<'a, 'py> Args<'a, 'py> {
    fn get(&mut self, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.read.push(key.to_owned());
        self.dict.get_item(key)
    }
    fn req(&mut self, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.get(key)?
            .ok_or_else(|| PyValueError::new_err(format!("strategy key {key:?} is required here")))
    }
    fn str(&mut self, key: &str) -> PyResult<PyBackedStr> {
        self.req(key)?.extract()
    }
    fn f64(&mut self, key: &str) -> PyResult<f64> {
        self.req(key)?.extract()
    }
    fn bool(&mut self, key: &str) -> PyResult<bool> {
        self.req(key)?.extract()
    }
    fn strs(&mut self, key: &str) -> PyResult<Vec<PyBackedStr>> {
        self.req(key)?.extract()
    }
    fn opt_strs(&mut self, key: &str) -> PyResult<Vec<PyBackedStr>> {
        self.get(key)?.map_or(Ok(vec![]), |v| v.extract())
    }
    fn done(self) -> PyResult<()> {
        for (k, _) in self.dict.iter() {
            let k: String = k.extract()?;
            if !self.read.contains(&k) {
                return Err(PyValueError::new_err(format!(
                    "strategy key {k:?} is not read by this strategy; it reads {:?}",
                    self.read
                )));
            }
        }
        Ok(())
    }
}

/// The parsed strategy, owning the strings it borrows from Python.
pub enum Parsed {
    Random(f64, f64, bool),
    Hints,
    Ids(Vec<PyBackedStr>, Vec<PyBackedStr>),
    Subjects(Vec<PyBackedStr>, Vec<PyBackedStr>),
    Indices(Vec<usize>, Vec<usize>),
    Loo {
        axis: Axis,
        role: Role,
        fold: Option<usize>,
        held: Vec<PyBackedStr>,
        test: Vec<PyBackedStr>,
        train: Vec<PyBackedStr>,
        val_fraction: f64,
        require: Require,
        allow_unpaired: bool,
    },
}

pub fn parse(dict: &Bound<'_, PyDict>) -> PyResult<Parsed> {
    let mut a = Args { dict, read: vec![] };
    let kind = KINDS.parse(&a.str("kind")?).map_err(|r| err(r.into()))?;
    let parsed = match kind {
        Kind::Random => Parsed::Random(
            a.f64("val_fraction")?,
            a.f64("test_fraction")?,
            a.bool("group_by_identity")?,
        ),
        Kind::PreSplit => match BYS.parse(&a.str("by")?).map_err(|r| err(r.into()))? {
            By::Hints => Parsed::Hints,
            By::Ids => Parsed::Ids(a.strs("val")?, a.strs("test")?),
            By::Subjects => Parsed::Subjects(a.strs("val")?, a.strs("test")?),
            By::Indices => Parsed::Indices(a.req("val")?.extract()?, a.req("test")?.extract()?),
        },
        Kind::LeaveOneOut => {
            let axis = AXES.parse(&a.str("axis")?).map_err(|r| err(r.into()))?;
            let role = ROLES.parse(&a.str("role")?).map_err(|r| err(r.into()))?;
            let fold: Option<usize> = a.get("fold")?.map(|v| v.extract()).transpose()?;
            let held = if fold.is_some() {
                vec![]
            } else {
                a.strs("held_out")?
            };
            let site_val = axis == Axis::Site && role == Role::Val;
            let (test, train) = (a.opt_strs("test_values")?, a.opt_strs("train_values")?);
            let require = if site_val {
                Require {
                    holdout_match: a.bool("require_holdout_match")?,
                    train_sites_match: a.bool("require_train_sites_match")?,
                }
            } else {
                Require {
                    holdout_match: true,
                    train_sites_match: true,
                }
            };
            Parsed::Loo {
                axis,
                role,
                fold,
                held,
                test,
                train,
                val_fraction: if role == Role::Test {
                    a.f64("val_fraction")?
                } else {
                    0.0
                },
                require,
                allow_unpaired: if axis == Axis::Contrast {
                    a.bool("allow_unpaired")?
                } else {
                    false
                },
            }
        }
    };
    a.done()?;
    Ok(parsed)
}

fn views(v: &[PyBackedStr]) -> Vec<&str> {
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
            Parsed::Hints => f(&SplitStrategy::PreSplit(Pick::Hints)),
            Parsed::Ids(v, t) => f(&SplitStrategy::PreSplit(Pick::Ids {
                val: &views(v),
                test: &views(t),
            })),
            Parsed::Subjects(v, t) => f(&SplitStrategy::PreSplit(Pick::Subjects {
                val: &views(v),
                test: &views(t),
            })),
            Parsed::Indices(v, t) => f(&SplitStrategy::PreSplit(Pick::Indices { val: v, test: t })),
            Parsed::Loo {
                axis,
                role,
                fold,
                held,
                test,
                train,
                val_fraction,
                require,
                allow_unpaired,
            } => {
                let held = views(held);
                f(&SplitStrategy::LeaveOneOut(LeaveOneOut {
                    axis: *axis,
                    held_out: fold.map_or(HeldOut::Values(&held), HeldOut::Fold),
                    role: *role,
                    test_values: &views(test),
                    train_values: &views(train),
                    val_fraction: *val_fraction,
                    require: *require,
                    allow_unpaired: *allow_unpaired,
                }))
            }
        }
    }
}
