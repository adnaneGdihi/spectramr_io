//! What the sparsity methods share: FISTA on Cartesian SENSE with a prox-friendly penalty, its
//! parameters and its metadata columns.

use super::super::algo::fista::{Fista, Options};
use super::super::algo::power::Source;
use super::super::meta::{Quality, QualityReq};
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use super::super::reg::Prox;
use super::super::space::{Norm, Op, Space, num, per};
use super::{Inputs, Record, Stat, absolute};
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
pub const FISTA: &[ParamSpec] = &[
    ParamSpec {
        name: "momentum",
        ty: Ty::Text,
        default: Default::Text("nesterov"),
        must: Must::OneOf(&["nesterov", "none"]),
        doc: "nesterov is FISTA, none the plain proximal gradient (ISTA).",
    },
    ParamSpec {
        name: "restart",
        ty: Ty::Text,
        default: Default::Text("none"),
        must: Must::OneOf(&["none", "gradient"]),
        doc: "gradient restarts an item's momentum when it points uphill.",
    },
    ParamSpec {
        name: "lipschitz",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "A bound of ||A||^2, whose inverse is the step; None takes the operator's own.",
    },
];
pub const INCOHERENT: &[QualityReq] = &[QualityReq {
    what: Quality::Incoherence,
    limit: 0.6,
}];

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
    let n = a.image_len();
    let mut b = s.vector(n)?;
    a.rhs(s, i.y, &mut b)?;
    let from = rec.norm2(s, &mut a, p.maybe("lipschitz")?)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let (lam, step) = (s.scalars(0.0)?, rec.at(Stat::Step));
    absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    s.map(Op::Div, num(1.0), per(rec.at(Stat::Lipschitz)), step)?;
    match i.x_init {
        Some(v) => s.copy(v, x)?,
        None => s.copy(&b, x)?,
    }
    let mut r = make(s, lam)?;
    let o = Options {
        rule: p.rule(S::HOST)?,
        momentum: p.text("momentum")? == "nesterov",
        // An estimated bound may be low; a step too large then shows as uphill momentum.
        restart: p.text("restart")? == "gradient" || from == Source::PowerIteration,
    };
    let mut f = Fista::start(s, n, o, &b, step, x)?;
    f.advance(s, o.rule.max_iter, (&mut a, &mut r), &b, step)?;
    s.copy(&f.x, x)?;
    rec.gate(s, &f.gate)?;
    rec.objective(s, &mut a, (x, i.y), Some(&mut r))
}
