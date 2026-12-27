//! `lsqr_sense`: the problem of `cg_sense` by LSQR.

use super::super::algo::stop::{Gate, Rule};
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat, absolute};
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use super::super::reg::{Prox, l2, l2::L2};
use super::super::space::{Op, Space, num, per};
use super::lsqr::{LSQR, Lsqr};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;

pub(in crate::solvers) const STOP: &[ParamSpec] = &stop(100, 1e-6, 1e-7);
pub(in crate::solvers) const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(0.0),
        doc: "The weight of mu/2 ||x - x_ref||^2, relative to the bound L of ||A||^2.",
    },
    SCALE,
];

pub static META: SolverMeta = SolverMeta {
    name: "lsqr_sense",
    doc: "cg_sense's problem by LSQR, which applies A and A^H separately and so keeps float32 \
          accuracy where A is ill conditioned.",
    citation: "Paige and Saunders, ACM Trans Math Softw 8:43 (1982)",
    family: Family::LinearLs,
    algorithm: LSQR,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: nothing,
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, i, p, &mut out[0], rec, |s, rule, a, u, from, x| {
        let mut f = Lsqr::start(s, rule, a, u, from)?;
        f.advance(s, rule.max_iter, a, x)?;
        Ok(f.gate)
    })
}

/// What a bidiagonalisation method starts from besides the data `M (y - A x)`: `mu`, `||A^H y||^2`
/// and `A^H y + mu x_ref`.
pub(in crate::solvers) type From<'a, S> = (
    &'a <S as Space>::Scalars,
    &'a <S as Space>::Scalars,
    <S as Space>::Vector,
);

/// The problem of `cg_sense` for `iterate(space, rule, A, M (y - A x), from, x)`, which returns the
/// gate it stopped by.
pub(in crate::solvers) fn solve<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    iterate: impl FnOnce(&S, Rule, &mut Sense<S>, S::Vector, From<S>, &mut S::Vector) -> Result<Gate<S>>,
) -> Result<()> {
    let y = i.y.kspace()?;
    // u = M y: what the operator's forward is compared with.
    let mut u = s.vector(i.coils.data())?;
    s.copy(y, &mut u)?;
    s.weigh(&i.coils, (&i.mask.0, i.mask.1), &mut u)?;
    let x_ref = i.x_ref;
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let n = a.image_len();
    rec.norm2(s, &mut a, None)?;
    let (mut b, reference2) = (s.vector(n)?, s.scalars(0.0)?);
    a.rhs(s, y, &mut b)?;
    s.dot(&b, &b, &reference2)?;
    let mu = s.scalars(0.0)?;
    absolute(s, p.number("mu")?, p, rec.at(Stat::Lipschitz), &mu)?;
    rec.put(s, Stat::Lam, per(&mu))?;
    match x_ref {
        Some(r) => {
            let mut ax = s.vector(Operator::<S>::data_len(&a))?;
            a.forward(s, r, &mut ax)?;
            s.axpby(num(-1.0), &ax, num(1.0), &mut u)?;
            s.copy(r, x)?;
        }
        None => s.zero(x)?,
    }
    let rule = p.rule(S::HOST)?;
    // Here x is x_ref or 0.
    s.axpby(per(&mu), x, num(1.0), &mut b)?;
    let gate = iterate(s, rule, &mut a, u, (&mu, &reference2, b), x)?;
    rec.gate(s, &gate)?;
    let mut d = s.vector(n)?;
    s.copy(x, &mut d)?;
    if let Some(r) = x_ref {
        s.axpby(num(-1.0), r, num(1.0), &mut d)?;
    }
    rec.objective(s, &mut a, (x, y), None)?;
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    L2::new(s, mu)?.value(s, &d, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)
}
