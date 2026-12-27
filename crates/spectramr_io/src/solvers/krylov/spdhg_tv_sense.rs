//! `spdhg_tv_sense`: the stochastic primal-dual hybrid gradient method (Chambolle, Ehrhardt,
//! Richtarik and Schoenlieb 2018) for `1/2 ||A x - y||^2 + lam TV(x) + h(x)`, whose dual is cut
//! into the blocks of coils and the total variation. A visit updates one dual, drawn with
//! probability `p_j`:
//!
//! `x+ = prox_{tau h}(x - tau zb)`, `u_j+ = prox_{sigma f_j*}(u_j + sigma K_j x+)`,
//! `dz = K_j^H (u_j+ - u_j)`, `z += dz`, `zb = z + dz / p_j`,
//! `tau = 0.99 min_j p_j / (sigma ||K_j||^2)`.
//!
//! The total variation has `p = 1/2` and each of `B` coil blocks `1 / (2 B)`; an iteration is
//! `2 B` visits, about one `A^H A`. With `order="all"` every dual is updated in each iteration,
//! `p = 1`: PDHG with the extrapolation in the dual.
//!
//! Test: `sqrt(||x - prox(x - K^H u)||^2 + L sum_b ||u_b - (A_b x - y_b)||^2 +
//! L^2 ||v - v+||^2 / sigma^2) <= tol ||A^H y||`, `L` the bound of `||A||^2`, all taken from the
//! iterates; `v+` is a dual step of the total variation. `L` puts the three in the units of
//! `A^H y`: without it large coil maps pass far from the minimum.

use super::blocks::{BLOCKS, Blocks, Draws, SEED, count};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat, absolute};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::reg::Split as _;
use crate::solvers::space::{Norm, Op, Space, neg, num, per};
use crate::solvers::splitting::pdhg::Constraint;
use crate::solvers::splitting::primal_dual::{STEPS, constraint};
use crate::solvers::splitting::shared::{WEIGHT, report};
use crate::solvers::splitting::terms::Term;
use crate::solvers::splitting::tv::{self, Tv};
use crate::solvers::splitting::tv_common::{TV, tv};

const SPDHG: Algorithm = Algorithm {
    name: "spdhg",
    takes: Takes::AnyPair,
};
const STOP: &[ParamSpec] = &stop(300, 1e-3, 1e-6);
const ORDER: &[ParamSpec] = &[
    ParamSpec {
        name: "order",
        ty: Ty::Text,
        default: Default::Text("random"),
        must: Must::OneOf(&["random", "all"]),
        doc: "random draws one dual per visit; all updates every dual in each iteration (PDHG).",
    },
    BLOCKS,
    SEED,
];

pub static META: SolverMeta = SolverMeta {
    name: "spdhg_tv_sense",
    doc: "Total-variation SENSE by the stochastic primal-dual method: each step uses one block of \
          coils or the penalty, drawn from the seed. tv_sense_pdhg minimises the same \
          objective without draws, and with 4 coils a pass of it is 3 to 5 times as fast.",
    citation: "Chambolle, Ehrhardt, Richtarik and Schoenlieb, SIAM J Optim 28:2783 (2018)",
    family: Family::PrimalDual,
    algorithm: SPDHG,
    operator: "sense_cartesian",
    regularisers: &[tv::PAIR],
    tier: 3,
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
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: true,
    params: &[WEIGHT, TV, STEPS, ORDER, STOP],
    refuse: |c, p| count("spdhg_tv_sense", p, c.coils.coils).map(|_| ()),
};

struct State<S: Space> {
    a: Blocks<S>,
    term: Tv<S>,
    gate: Gate<S>,
    sigma: f64,
    tau: S::Scalars,
    /// The bound of `||A||^2`.
    top: S::Scalars,
    set: Constraint,
    x: S::Vector,
    next: S::Vector,
    z: S::Vector,
    bar: S::Vector,
    image: S::Vector,
    /// `(M y_b, u_b)` of the blocks.
    coils: Vec<(S::Vector, S::Vector)>,
    /// `v` and two of its length.
    v: [S::Vector; 3],
    size: S::Scalars,
    part: S::Scalars,
    step: S::Scalars,
}

fn constrain<S: Backend>(s: &S, set: &Constraint, x: &mut S::Vector) -> Result<()> {
    match set {
        Constraint::None => Ok(()),
        Constraint::Set(set) => s.project(*set, None, x),
    }
}

impl<S: Backend> State<S> {
    /// `x+ = prox(x - tau zb)`, an ended item held.
    fn descend(&mut self, s: &S) -> Result<()> {
        s.axpbz(neg(&self.tau), &self.bar, num(1.0), &self.x, &mut self.next)?;
        constrain(s, &self.set, &mut self.next)?;
        s.hold(&self.gate.active, &self.x, &mut self.next)?;
        std::mem::swap(&mut self.x, &mut self.next);
        s.copy(&self.z, &mut self.bar)
    }

    /// The dual step of block `b`, or of the penalty after the last; `zb += (1 + 1/p) dz`,
    /// `z += dz`.
    fn ascend(&mut self, s: &S, j: usize, p: f64) -> Result<()> {
        let sigma = self.sigma;
        if j < self.coils.len() {
            let (y, u) = &mut self.coils[j];
            // The block's buffer: A x, then u+ - u = (sigma (A x - y) - sigma u) / (1 + sigma).
            let part = sigma / (1.0 + sigma);
            let d = self.a.forward(s, j, &self.x)?;
            s.axpby(num(-part), y, num(part), d)?;
            s.axpby(num(-part), u, num(1.0), d)?;
            s.axpby(num(1.0), d, num(1.0), u)?;
            self.a.home(s, j, 1, &mut self.image)?;
        } else {
            let [v, k, d] = &mut self.v;
            self.term.analyse(s, &self.x, k)?;
            s.axpby(num(1.0), v, num(sigma), k)?;
            s.map(Op::Add, num(sigma), num(0.0), &self.step)?;
            self.term.dual_prox(s, &self.step, k)?;
            s.axpbz(num(-1.0), v, num(1.0), k, d)?;
            std::mem::swap(v, k);
            self.term.synthesise(s, d, &mut self.image)?;
        }
        s.axpby(num(1.0), &self.image, num(1.0), &mut self.z)?;
        s.axpby(num(1.0 + 1.0 / p), &self.image, num(1.0), &mut self.bar)
    }

    /// The optimality residual of the active items into the gate.
    fn residual(&mut self, s: &S) -> Result<()> {
        s.map(Op::Add, num(0.0), num(0.0), &self.size)?;
        let [v, k, d] = &mut self.v;
        self.term.synthesise(s, v, &mut self.next)?;
        self.term.analyse(s, &self.x, k)?;
        s.axpby(num(1.0), v, num(self.sigma), k)?;
        s.map(Op::Add, num(self.sigma), num(0.0), &self.step)?;
        self.term.dual_prox(s, &self.step, k)?;
        s.axpbz(num(-1.0 / self.sigma), v, num(1.0 / self.sigma), k, d)?;
        s.dot(d, d, &self.size)?;
        s.map(Op::Mul, per(&self.size), per(&self.top), &self.size)?;
        for (b, (y, u)) in self.coils.iter().enumerate() {
            let r = self.a.forward(s, b, &self.x)?;
            s.axpby(num(-1.0), y, num(1.0), r)?;
            s.axpby(num(-1.0), u, num(1.0), r)?;
            s.dot(r, r, &self.part)?;
            s.map(Op::Add, per(&self.size), per(&self.part), &self.size)?;
            self.a.adjoint(s, b, u, &mut self.image)?;
            s.axpby(num(1.0), &self.image, num(1.0), &mut self.next)?;
        }
        s.map(Op::Mul, per(&self.size), per(&self.top), &self.size)?;
        // x - P(x - K^H u).
        s.axpby(num(1.0), &self.x, num(-1.0), &mut self.next)?;
        constrain(s, &self.set, &mut self.next)?;
        s.dot_diff((&self.x, &self.next), (&self.x, &self.next), &self.part)?;
        s.map(Op::Add, per(&self.size), per(&self.part), &self.size)?;
        self.gate.sized(s, &self.size, &self.part)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (y, g) = (i.y.kspace()?, i.coils.grid);
    let (plane, n) = ((g.h, g.w), g.n());
    let blocks = count(META.name, p, i.coils.coils)?;
    let mut a = Blocks::new(s, i.coils, i.maps.as_ref(), i.mask, blocks)?;
    let mut b = s.vector(n)?;
    a.rhs(s, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    let term = tv(p, lam, plane, n)?;
    let (all, sigma) = (p.text("order")? == "all", p.number("sigma")?);
    let rule = p.rule(S::HOST)?;
    let (tau, size, part) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    // 1 / tau = sigma max_j ||K_j||^2 / p_j, or sigma ||K||^2 when all are updated.
    let share = 1.0 / (2 * blocks) as f64;
    if all {
        s.map(
            Op::Add,
            per(rec.at(Stat::Lipschitz)),
            num(term.norm2()),
            &tau,
        )?;
    } else {
        for b in 0..blocks {
            a.bound_of(s, b, (&size, &part))?;
            s.map(Op::Max, per(&tau), per(&size), &tau)?;
        }
        s.map(Op::Mul, per(&tau), num(1.0 / share), &tau)?;
        s.map(Op::Max, per(&tau), num(2.0 * term.norm2()), &tau)?;
    }
    s.map(Op::Mul, per(&tau), num(sigma), &tau)?;
    s.map(Op::Div, num(0.99), per(&tau), &tau)?;
    rec.put(s, Stat::Step, per(&tau))?;
    let mut coils = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let len = a.data_len(b);
        let mut my = s.vector(len)?;
        a.cut(s, b, y, &mut my)?;
        coils.push((my, s.vector(len)?));
    }
    let m = term.dual_len();
    let top = s.scalars(0.0)?;
    s.map(Op::Add, per(rec.at(Stat::Lipschitz)), num(0.0), &top)?;
    let mut f = State {
        a,
        term,
        gate: Gate::new(s, rule)?,
        sigma,
        tau,
        top,
        set: constraint(p)?,
        x: s.vector(n)?,
        next: s.vector(n)?,
        z: s.vector(n)?,
        bar: s.vector(n)?,
        image: s.vector(n)?,
        coils,
        v: [s.vector(m)?, s.vector(m)?, s.vector(m)?],
        size,
        part,
        step: s.scalars(0.0)?,
    };
    s.dot(&b, &b, &f.gate.reference2)?;
    if let Some(v) = i.x_init {
        s.copy(v, &mut f.x)?;
    }
    let mut draws = Draws::new(META.name, p)?;
    for _ in 0..f.gate.left(rule.max_iter) {
        if all {
            f.descend(s)?;
            (0..=blocks).try_for_each(|j| f.ascend(s, j, 1.0))?;
        } else {
            for _ in 0..2 * blocks {
                let u = draws.next()? as usize;
                f.descend(s)?;
                match u % 2 {
                    0 => f.ascend(s, blocks, 0.5)?,
                    _ => f.ascend(s, u / 2 % blocks, share)?,
                }
            }
        }
        if f.gate.due_next() {
            f.residual(s)?;
        }
        if !f.gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    rec.gate(s, &f.gate)?;
    s.copy(&f.x, &mut out[0])?;
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut f.term];
    let [kx, ..] = f.v;
    report(s, rec, &mut f.a, (&f.x, i.y), terms, (&mut [kx], &f.size))
}
