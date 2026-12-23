//! What the lane's methods on Cartesian SENSE share: the right-hand side, the weight in the
//! objective's units, the start and the objective at the end.

use super::super::methods::{Inputs, Record, Stat, absolute, rhs};
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE};
use super::super::space::{Norm, Op, Space, per};
use super::terms::Term;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::types::Given;

pub const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of the penalty, relative to the item's max |A^H y|; try 0.001 to 0.01.",
    },
    SCALE,
];

/// A parsed problem: `A`, `b = A^H y`, the penalty weight and, when asked, `y` as `A` weighs it.
pub struct Problem<S: Space> {
    pub a: Sense<S>,
    pub b: S::Vector,
    pub lam: S::Scalars,
    pub my: Option<S::Vector>,
}

/// Builds the problem and puts `x_init`, or 0, into `x`. `||A||^2` goes to the record.
pub fn problem<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    weighed: bool,
) -> Result<Problem<S>> {
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let my = match weighed {
        true => {
            let mut my = s.vector(i.coils.data())?;
            s.copy(i.y.kspace()?, &mut my)?;
            s.weigh(&i.coils, (&i.mask.0, i.mask.1), &mut my)?;
            Some(my)
        }
        false => None,
    };
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let mut b = s.vector(a.image_len())?;
    rhs(s, &mut a, i.y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    match i.x_init {
        Some(v) => s.copy(v, x)?,
        None => s.zero(x)?,
    }
    Ok(Problem { a, b, lam, my })
}

/// One `K x` buffer per term, for [`report`].
pub fn buffers<S: Backend>(s: &S, terms: &[&mut dyn Term<S>]) -> Result<Vec<S::Vector>> {
    terms.iter().map(|t| s.vector(t.dual_len())).collect()
}

/// The data residual and the objective at `x`.
pub fn report<S: Backend>(
    s: &S,
    rec: &Record<S>,
    a: &mut impl Operator<S>,
    (x, y): (&S::Vector, Given<&S::Vector>),
    terms: &mut [&mut dyn Term<S>],
    (kx, value): (&mut [S::Vector], &S::Scalars),
) -> Result<()> {
    rec.objective(s, a, (x, y), None)?;
    let j = rec.at(Stat::Objective);
    for (t, u) in terms.iter_mut().zip(kx) {
        t.analyse(s, x, u)?;
        t.value_of(s, u, value)?;
        s.map(Op::Add, per(j), per(value), j)?;
    }
    Ok(())
}
