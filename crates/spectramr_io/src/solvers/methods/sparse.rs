//! What the sparsity methods share: FISTA on Cartesian SENSE with a prox-friendly penalty, its
//! parameters and its metadata columns.

use super::super::algo::fista::{Fista, Options};
use super::super::algo::power::Source;
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use super::super::reg::{Prox, elastic::Elastic};
use super::super::space::{Norm, Op, Space, num, per};
use super::{Given, Inputs, Record, Stat, absolute, rhs};
use crate::core::error::Result;
use crate::sample::args::Ty;

pub const STOP: &[ParamSpec] = &stop(100, 1e-4, 1e-6);
pub const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of the L1 norm, relative to the item's max |A^H y|. The best value depends \
              on the data; try 0.001 to 0.05.",
    },
    SCALE,
];
pub const LIPSCHITZ: ParamSpec = ParamSpec {
    name: "lipschitz",
    ty: Ty::Maybe(&Ty::Number),
    default: Default::None,
    must: Must::Above(0.0),
    doc: "A bound of ||A||^2, whose inverse is the step; None takes the operator's own, and a value below it is refused.",
};
pub const RESTART: ParamSpec = ParamSpec {
    name: "restart",
    ty: Ty::Text,
    default: Default::Text("none"),
    must: Must::OneOf(&["none", "gradient"]),
    doc: "gradient restarts an item's momentum when it points uphill.",
};
/// The quadratic part of an elastic net.
pub const ELASTIC: &[ParamSpec] = &[ParamSpec {
    name: "mu",
    ty: Ty::Number,
    default: Default::Number(0.0),
    must: Must::AtLeast(0.0),
    doc: "Adds mu/2 ||x||^2 (elastic net), relative to the bound of ||A||^2 as in cg_sense.",
}];
pub const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "momentum",
        ty: Ty::Text,
        default: Default::Text("nesterov"),
        must: Must::OneOf(&["nesterov", "none"]),
        doc: "nesterov is FISTA, none the plain proximal gradient (ISTA).",
    },
    RESTART,
    LIPSCHITZ,
];

/// `r` with the quadratic part of [`ELASTIC`]; to be called once `rec` holds the bound.
pub fn elastic<S: Space, R: Prox<S>>(
    s: &S,
    p: &Params,
    rec: &Record<S>,
    r: R,
) -> Result<Elastic<S, R>> {
    let mu = match p.number("mu")? {
        0.0 => None,
        mu => {
            let own = s.scalars(0.0)?;
            absolute(s, mu, p, rec.at(Stat::Lipschitz), &own)?;
            Some(own)
        }
    };
    Elastic::new(s, r, mu)
}

/// FISTA from `x_init` or `A^H y`, with `make(space, lam)` the penalty at its absolute weight.
pub fn solve<S: Space, R: Prox<S>>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    make: impl FnOnce(&S, S::Scalars) -> Result<R>,
) -> Result<()> {
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let from = Start {
        y: i.y,
        x_init: i.x_init,
        plane,
    };
    solve_on(s, &mut a, from, p, x, rec, make)
}

/// What [`solve_on`] starts from: `x_init`, else `A^H y`.
pub(crate) struct Start<'a, V> {
    pub y: Given<&'a V>,
    pub x_init: Option<&'a V>,
    /// The image's `(h, w)`.
    pub plane: (usize, usize),
}

/// [`solve`] on any operator `A`.
pub(crate) fn solve_on<S: Space, R: Prox<S>>(
    s: &S,
    a: &mut impl Operator<S>,
    from: Start<'_, S::Vector>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    make: impl FnOnce(&S, S::Scalars) -> Result<R>,
) -> Result<()> {
    descend(s, a, from, p, x, rec, |s| {
        let lam = s.scalars(0.0)?;
        absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
        rec.put(s, Stat::Lam, per(&lam))?;
        make(s, lam)
    })
}

/// The iteration with any prox, `make` called once the data's scale, the bound and the step are in
/// `rec`. A method that declares no `momentum` takes plain proximal gradient steps.
pub(crate) fn descend<S: Space, R: Prox<S>>(
    s: &S,
    a: &mut impl Operator<S>,
    from: Start<'_, S::Vector>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    make: impl FnOnce(&S) -> Result<R>,
) -> Result<()> {
    let Start { y, x_init, plane } = from;
    let n = a.image_len();
    let mut b = s.vector(n)?;
    rhs(s, a, y, &mut b)?;
    let from = rec.norm2(s, a, p.maybe("lipschitz")?)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let step = rec.at(Stat::Step);
    s.map(Op::Div, num(1.0), per(rec.at(Stat::Lipschitz)), step)?;
    match x_init {
        Some(v) => s.copy(v, x)?,
        None => {
            s.copy(&b, x)?;
            // `A^H y` of an operator without a closed bound is unnormalised, `||A||^2` too large a
            // start: divide it by that.
            let unbounded = match from {
                Source::Given => !a.bound(s, &s.scalars(0.0)?)?,
                found => found == Source::PowerIteration,
            };
            if unbounded {
                s.scale(per(step), x)?;
            }
        }
    }
    let mut r = make(s)?;
    let mut rule = p.rule(S::HOST)?;
    if r.moving() {
        rule.tol = 0.0;
    }
    let momentum = match p.declares("momentum") {
        true => p.text("momentum")?,
        false => "none",
    };
    let o = Options {
        rule,
        momentum: momentum == "nesterov" || momentum == "auto" && !r.moving(),
        // An estimated bound may be low; a step too large then shows as uphill momentum.
        restart: p.declares("restart") && p.text("restart")? == "gradient"
            || from == Source::PowerIteration,
    };
    let mut f = Fista::start(s, n, o, &b, step, x)?;
    f.advance(s, o.rule.max_iter, (a, &mut r), &b, step)?;
    s.copy(&f.x, x)?;
    rec.gate(s, &f.gate)?;
    rec.objective(s, a, (x, y), Some(&mut r))
}
