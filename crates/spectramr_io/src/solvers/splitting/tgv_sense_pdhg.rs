//! `tgv_sense_pdhg`: second-order total generalised variation on SENSE, by PDHG on the stacked
//! primal `(x, v)`.

use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coef, Op, num, per};
use super::pdhg::{Constraint, Options, PDHG, Pdhg};
use super::primal_dual::STOP;
use super::shared::{Problem, WEIGHT, buffers, problem};
use super::terms::Term;
use super::tgv::{self, First, Padded, Second};
use super::{Along, Stencil};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;

const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "alpha_ratio",
        ty: Ty::Number,
        default: Default::Number(2.0),
        must: Must::Above(0.0),
        doc: "alpha0 / alpha1; lam is alpha1.",
    },
    ParamSpec {
        name: "sigma",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::Above(0.0),
        doc: "The dual step; the primal one follows from it and the operator norm.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "tgv_sense_pdhg",
    doc: "Second-order TGV SENSE: argmin 1/2 ||A x - y||^2 + min_v alpha1 ||D x - v||_{2,1} + \
          alpha0 ||E v||_{2,1}, without the staircasing of TV. `objective` takes the penalties at the \
          solve's own v, so it is an upper bound on the minimum over v until convergence.",
    citation: "Bredies et al., SIAM J Imaging Sci 3:492 (2010); Knoll et al., Magn Reson Med \
               65:480 (2011)",
    family: Family::PrimalDual,
    algorithm: PDHG,
    operator: "sense_cartesian",
    regularisers: &[tgv::PAIR],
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
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STEPS, STOP],
    refuse: nothing,
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (g, y) = (i.coils.grid, i.y.kspace()?);
    let (plane, n) = ((g.h, g.w), g.n());
    let Problem { a, b, lam, my } = problem(s, i, p, x, rec, true)?;
    let mut a = Padded::new(s, a, plane, n)?;
    let block = Stencil {
        along: Along::Block,
        adjoint: false,
        neumann: false,
    };
    let (mut rhs, mut start) = (s.vector(3 * n)?, s.vector(3 * n)?);
    s.stencil(plane, n, block, (1.0, false), (&b, 0), (&mut rhs, 0))?;
    s.stencil(plane, n, block, (1.0, false), (x, 0), (&mut start, 0))?;
    let alpha0 = s.scalars(0.0)?;
    let ratio = Coef {
        k: p.number("alpha_ratio")?,
        s: Some(&lam),
    };
    s.map(Op::Add, ratio, num(0.0), &alpha0)?;
    let mut first = First { lam, plane, n };
    let mut second = Second {
        lam: alpha0,
        plane,
        n,
    };
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut first, &mut second];
    let o = Options {
        rule: p.rule(S::HOST)?,
        sigma: p.number("sigma")?,
        gradient: false,
        constraint: Constraint::None,
    };
    let my = match my {
        Some(v) => v,
        None => s.vector(0)?,
    };
    let lip = rec.at(Stat::Lipschitz);
    let mut f = Pdhg::start(s, o, &mut a, terms, lip, &rhs, my, &start)?;
    let mut kx = buffers(s, terms)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, terms)?;
    s.stencil(plane, n, block, (1.0, false), (&f.x, 0), (x, 0))?;
    rec.put(s, Stat::Step, per(f.step()))?;
    rec.gate(s, &f.gate)?;
    // The data term at x, the penalties at (x, v).
    rec.objective(s, &mut a.a, (x, y), None)?;
    let j = rec.at(Stat::Objective);
    for (t, u) in terms.iter_mut().zip(&mut kx) {
        t.analyse(s, &f.x, u)?;
        t.value_of(s, u, &value)?;
        s.map(Op::Add, per(j), per(&value), j)?;
    }
    Ok(())
}
