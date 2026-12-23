//! Cycle spinning (Coifman and Donoho 1995) with one random shift for each iteration: the prox acts
//! on `roll(-d)` of the image. Nothing is averaged over shifts, so the iterate keeps moving.

use crate::core::error::{Error, Result};
use crate::rng::seed::{Item, derive_seed};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::methods::sparse::{LIPSCHITZ, RESTART};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::{Prox, shifts::Shifts};

pub const SHIFT: &[ParamSpec] = &[
    ParamSpec {
        name: "shift",
        ty: Ty::Text,
        default: Default::Text("fixed"),
        must: Must::OneOf(&["fixed", "random"]),
        doc: "random moves the image round by one new shift below 2^levels in every iteration \
              (cycle spinning; needs seed), which reduces blocking artefacts. No objective is \
              minimised then: the convergence class of the method does not hold, all max_iter iterations run whatever \
              tol is, no item ends as converged, and info[\"objective\"] is that of shift=\"fixed\" \
              at the result.",
    },
    ParamSpec {
        name: "seed",
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(0.0),
        doc: "The root the random shifts derive from; every item draws the same ones.",
    },
];

/// Those of the L1 methods, with the momentum that suits `shift`.
pub const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "momentum",
        ty: Ty::Text,
        default: Default::Text("auto"),
        must: Must::OneOf(&["auto", "nesterov", "none"]),
        doc: "nesterov is FISTA, none the plain proximal gradient (ISTA); auto is nesterov with \
              shift=\"fixed\" and none with \"random\", whose noise momentum amplifies.",
    },
    RESTART,
    LIPSCHITZ,
];

pub fn refuse(method: &str, p: &Params) -> Result<()> {
    if p.text("shift")? == "random" && p.integer("seed")?.is_none() {
        return Err(Error::Value(format!(
            "{method}: shift=\"random\" requires seed"
        )));
    }
    Ok(())
}

pub struct Cycled<S: Backend, R> {
    r: R,
    plane: (usize, usize),
    period: (usize, usize),
    draws: Option<Shifts>,
    moved: S::Vector,
}

impl<S: Backend, R: Prox<S>> Cycled<S, R> {
    /// `r` on vectors of `n` elements, as `method`'s [`SHIFT`] and `levels` say.
    pub fn new(
        s: &S,
        r: R,
        method: &str,
        p: &Params,
        plane: (usize, usize),
        n: usize,
    ) -> Result<Self> {
        let draws = match (p.text("shift")?, p.integer("seed")?) {
            ("random", Some(root)) => {
                let path = format!("solvers:{method}:shift");
                Some(Shifts::new(derive_seed(
                    Item::Int(root.into()),
                    &path,
                    &[],
                )?))
            }
            _ => None,
        };
        let period = 1 << p.count("levels")?;
        Ok(Cycled {
            moved: s.vector(if draws.is_some() { n } else { 0 })?,
            r,
            plane,
            period: (period, period),
            draws,
        })
    }
}

impl<S: Backend, R: Prox<S>> Prox<S> for Cycled<S, R> {
    fn moving(&self) -> bool {
        self.draws.is_some()
    }

    /// Of the unshifted image: the shifted ones have no objective in common.
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.r.value(s, x, out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        let Some(shifts) = &mut self.draws else {
            return self.r.prox(s, step, x);
        };
        let ((h, w), by) = (self.plane, shifts.next(self.period)?);
        let back = ((h - by.0 % h) % h, (w - by.1 % w) % w);
        s.roll(self.plane, back, x, &mut self.moved)?;
        self.r.prox(s, step, &mut self.moved)?;
        s.roll(self.plane, by, &self.moved, x)
    }
}
