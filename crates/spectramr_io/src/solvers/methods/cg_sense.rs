//! `cg_sense`: conjugate gradients on `(A^H A + mu I) x = A^H y + mu x_ref`.

use super::super::algo::cg::{CG, Cg};
use super::super::algo::stop::{Gate, Rule};
use super::super::gfactor::G_FACTOR_P95;
use super::super::meta::*;
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use super::super::reg::{Prox, l2, l2::L2};
use super::super::space::{Op, Space, num, per};
use super::{Given, Inputs, Record, Stat, absolute, rhs};
use crate::core::error::Result;
use crate::sample::args::Ty;

pub(crate) const STOP: &[ParamSpec] = &stop(100, 1e-6, 1e-7);
pub(crate) const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(0.0),
        doc: "The weight of mu/2 ||x - x_ref||^2, relative to the bound L of ||A||^2. With 0 the \
              iterates come to fit noise: set max_iter in [5, 30].",
    },
    SCALE,
];

pub static META: SolverMeta = SolverMeta {
    name: "cg_sense",
    doc: "Least-squares SENSE with an optional Tikhonov term: argmin 1/2 ||A x - y||^2 + \
          mu/2 ||x - x_ref||^2. With mu = 0 from a zero start it tends to the minimum-norm \
          least-squares solution, and few iterations act as the regularisation.",
    citation: "Pruessmann et al., Magn Reson Med 46:638 (2001)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard; with mu = 0 the system is singular where the local reduction \
                  exceeds the coil count",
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
    optional: &[
        Input::Weights,
        Input::ReferenceImage,
        Input::InitialImage,
        Input::Adjoint,
    ],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[G_FACTOR_P95],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: nothing,
};

pub fn run<S: Space>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    cg_on(s, &mut a, (i.y, i.x_init, i.x_ref), p, &mut out[0], rec)
}

/// The data, the start and the reference image of a solve.
pub(crate) type Data<'a, V> = (Given<&'a V>, Option<&'a V>, Option<&'a V>);

/// The method on any operator `A`.
pub(crate) fn cg_on<S: Space>(
    s: &S,
    a: &mut impl Operator<S>,
    (y, x_init, x_ref): Data<'_, S::Vector>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
) -> Result<()> {
    normal_on(s, a, (y, x_init, x_ref), p, x, rec, |s, apply, b, start| {
        let Start {
            n,
            rule,
            x,
            from_zero,
        } = start;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| apply(s, v, out);
        let mut cg = Cg::start(s, n, rule, &mut apply, b, (&*x, from_zero))?;
        cg.advance(s, rule.max_iter, &mut apply, x)?;
        Ok(cg.gate)
    })
}

/// `out = N v`, of a system some solver iterates on.
pub(crate) type Apply<'a, S> =
    dyn FnMut(&S, &<S as Space>::Vector, &mut <S as Space>::Vector) -> Result<()> + 'a;

/// Where a solver of `N x = b` begins: `x`, vectors of `n` elements per item.
pub(crate) struct Start<'a, V> {
    pub n: usize,
    pub rule: Rule,
    pub x: &'a mut V,
    /// Whether `x` is known to be 0.
    pub from_zero: bool,
}

/// `(A^H A + mu) x = A^H y + mu x_ref` for any `solve(space, N, b, start)`, which returns the gate
/// it stopped by.
pub(crate) fn normal_on<S: Space>(
    s: &S,
    a: &mut impl Operator<S>,
    (y, x_init, x_ref): Data<'_, S::Vector>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    solve: impl FnOnce(&S, &mut Apply<S>, &S::Vector, Start<S::Vector>) -> Result<Gate<S>>,
) -> Result<()> {
    let n = a.image_len();
    let mut b = s.vector(n)?;
    rhs(s, a, y, &mut b)?;
    rec.norm2(s, a, None)?;
    let mu = s.scalars(0.0)?;
    absolute(s, p.number("mu")?, p, rec.at(Stat::Lipschitz), &mu)?;
    rec.put(s, Stat::Lam, per(&mu))?;
    if let Some(r) = x_ref {
        s.axpby(per(&mu), r, num(1.0), &mut b)?;
    }
    match x_init {
        Some(v) => {
            s.copy(v, x)?;
            // b = 0 has the solution 0 whatever the start.
            let any = s.scalars(0.0)?;
            s.dot(&b, &b, &any)?;
            s.map(Op::Gt, per(&any), num(0.0), &any)?;
            s.scale(per(&any), x)?;
        }
        None => s.zero(x)?,
    }
    let mut l2 = L2::new(s, mu)?;
    let shifted = p.number("mu")? > 0.0;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.normal(s, v, out)?;
        if shifted {
            l2.add_gradient(s, v, out)?;
        }
        Ok(())
    };
    let start = Start {
        n,
        rule: p.rule(S::HOST)?,
        x: &mut *x,
        from_zero: x_init.is_none(),
    };
    let gate = solve(s, &mut apply, &b, start)?;
    rec.gate(s, &gate)?;
    // The penalty is about x_ref; b has served its purpose and holds the difference.
    s.copy(x, &mut b)?;
    if let Some(r) = x_ref {
        s.axpby(num(-1.0), r, num(1.0), &mut b)?;
    }
    rec.objective(s, a, (x, y), None)?;
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    l2.value(s, &b, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)
}
