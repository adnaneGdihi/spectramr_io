//! `nlcg`: wavelet L1 smoothed at 0, by nonlinear conjugate gradients.
//!
//! `d = -g + max(0, <g, g - g_old> / ||g_old||^2) d` (Polak-Ribiere+) and the closed-form step
//! `-<g, d> / (<d, A^H A d> + lam sum |e|^2 / sqrt(|c|^2 + eps))`, `c = D Psi x`, `e = D Psi d`:
//! the minimiser along `d` of the quadratic that touches the objective at `x` and lies above it
//! (Labat and Idier 2008). It never increases the objective and needs no trial step, so nothing is
//! read back. An iteration is one `A^H A` and two wavelet transforms, as in FISTA.
//!
//! Test: `||g|| <= tol ||A^H y||` with `g` taken from `x` itself in the rounds that test.

use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::dynamic::{Smooth, packed};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, bank, levels_fit};
use crate::solvers::methods::sparse::WEIGHT;
use crate::solvers::methods::{Inputs, Record, Stat, absolute, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::reg::wavelet;
use crate::solvers::space::{Corner, Norm, Op, neg, num, per};

const NLCG: Algorithm = Algorithm {
    name: "nlcg",
    takes: Takes::AnyPair,
};
const STOP: &[ParamSpec] = &stop(200, 1e-3, 1e-6);
const SMOOTH: &[ParamSpec] = &[ParamSpec {
    name: "smoothing",
    ty: Ty::Number,
    default: Default::Number(1e-3),
    must: Must::Above(0.0),
    doc: "sqrt(eps) relative to max |A^H y| / ||A||^2. Smaller is closer to L1 and needs more \
          iterations: 1e-2, 1e-3 and 1e-4 end 5 %, 0.5 % and 0.05 % above the L1 minimum on a \
          64 x 64 phantom, after about 30, 100 and 500.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "nlcg",
    doc: "Compressed-sensing SENSE with a smoothed L1 norm: argmin 1/2 ||A x - y||^2 + \
          lam sum sqrt(|D Psi x|^2 + eps), by Polak-Ribiere conjugate gradients with a closed-form \
          step. The paper's objective has no 1/2, so its weight is twice lam. l1_wavelet solves \
          the unsmoothed problem at the same cost per iteration.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Labat and Idier, J Optim Theory Appl \
               136:43 (2008)",
    family: Family::Nonlinear,
    algorithm: NLCG,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: false,
    draws: false,
    params: &[WEIGHT, SMOOTH, WAVELET, STOP],
    refuse: levels_fit,
};

/// `lam sum sqrt(|D Psi x|^2 + eps)`.
struct Penalty<S: Backend> {
    lam: S::Scalars,
    eps: S::Scalars,
    bank: Bank,
    taps: S::Weights,
    plane: (usize, usize),
    free: Corner,
    /// `1 / sqrt(|c|^2 + eps)`, packed, 0 on the free band.
    w: S::Vector,
    tmp: S::Vector,
}

impl<S: Backend> Penalty<S> {
    fn wavelet(&mut self, s: &S, inverse: bool, x: &mut S::Vector) -> Result<()> {
        s.wavelet(
            &self.bank,
            &self.taps,
            self.plane,
            inverse,
            x,
            &mut self.tmp,
        )
    }

    fn weigh(&mut self, s: &S, kind: Smooth, c: &S::Vector) -> Result<()> {
        s.smooth_power(kind, &self.eps, self.plane, self.free, c, &mut self.w)
    }

    /// `out` = the penalty at the coefficients `c`; the weights are overwritten.
    fn value(&mut self, s: &S, c: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.weigh(s, Smooth::Root, c)?;
        s.dot(&self.w, &self.w, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}

struct State<S: Backend> {
    /// `A^H A x - A^H y`.
    r: S::Vector,
    /// `Psi x`.
    c: S::Vector,
    g: S::Vector,
    old: S::Vector,
    old2: S::Scalars,
    /// The direction, `A^H A d` and `Psi d`.
    d: S::Vector,
    nd: S::Vector,
    e: S::Vector,
    u: S::Vector,
    size: S::Scalars,
    part: S::Scalars,
    step: S::Scalars,
}

impl<S: Backend> State<S> {
    fn new(s: &S, n: usize) -> Result<Self> {
        let v = || s.vector(n);
        Ok(State {
            r: v()?,
            c: v()?,
            g: v()?,
            old: v()?,
            old2: s.scalars(0.0)?,
            d: v()?,
            nd: v()?,
            e: v()?,
            u: v()?,
            size: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
            step: s.scalars(0.0)?,
        })
    }

    /// `r` and `c` from `x`, free of the recurrences' drift.
    fn renew(
        &mut self,
        s: &S,
        a: &mut Sense<S>,
        q: &mut Penalty<S>,
        (x, b): (&S::Vector, &S::Vector),
    ) -> Result<()> {
        a.normal(s, x, &mut self.r)?;
        s.axpby(num(-1.0), b, num(1.0), &mut self.r)?;
        s.copy(x, &mut self.c)?;
        q.wavelet(s, false, &mut self.c)
    }

    /// `g` at `x`, its squared norm into the gate.
    fn gradient(&mut self, s: &S, q: &mut Penalty<S>, gate: &Gate<S>) -> Result<()> {
        std::mem::swap(&mut self.g, &mut self.old);
        q.weigh(s, Smooth::Weight, &self.c)?;
        s.weigh_add(&q.w, &self.c, num(0.0), &self.c, &mut self.g)?;
        q.wavelet(s, true, &mut self.g)?;
        s.axpby(num(1.0), &self.r, per(&q.lam), &mut self.g)?;
        s.dot(&self.g, &self.g, &self.size)?;
        gate.sized(s, &self.size, &self.part)
    }

    /// The next `x`, with `r` and `c` by recurrence. An ended item takes a step of 0.
    fn advance(
        &mut self,
        s: &S,
        a: &mut Sense<S>,
        q: &mut Penalty<S>,
        gate: &Gate<S>,
        x: &mut S::Vector,
    ) -> Result<()> {
        let (g2, part, step) = (&gate.size2, &self.part, &self.step);
        // beta = max(0, (||g||^2 - <g, g_old>) / ||g_old||^2), 0 in the first round.
        s.dot(&self.g, &self.old, part)?;
        s.map(Op::Sub, per(g2), per(part), part)?;
        s.map(Op::Div, per(part), per(&self.old2), part)?;
        s.map(Op::Max, per(part), num(0.0), part)?;
        s.axpby(num(-1.0), &self.g, per(part), &mut self.d)?;
        s.map(Op::Add, per(g2), num(0.0), &self.old2)?;

        a.normal(s, &self.d, &mut self.nd)?;
        s.copy(&self.d, &mut self.e)?;
        q.wavelet(s, false, &mut self.e)?;
        s.weigh_add(&q.w, &self.e, num(0.0), &self.e, &mut self.u)?;
        s.dot(&self.e, &self.u, step)?;
        s.map(Op::Mul, per(step), per(&q.lam), step)?;
        s.dot(&self.d, &self.nd, part)?;
        s.map(Op::Add, per(step), per(part), step)?;
        gate.finite(s, step)?;
        s.dot(&self.g, &self.d, part)?;
        s.map(Op::Div, neg(part), per(step), step)?;
        s.map(Op::Gate, per(step), per(&gate.active), step)?;
        s.axpby(per(step), &self.d, num(1.0), x)?;
        s.axpby(per(step), &self.nd, num(1.0), &mut self.r)?;
        s.axpby(per(step), &self.e, num(1.0), &mut self.c)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    let (plane, n) = ((g.h, g.w), g.n());
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let mut b = s.vector(n)?;
    rhs(s, &mut a, i.y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let scale = rec.at(Stat::DataScale);
    s.measure(Norm::Peak, plane, (0, 0), &b, scale)?;
    let (lam, eps) = (s.scalars(0.0)?, s.scalars(0.0)?);
    absolute(s, p.number("lam")?, p, scale, &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    s.map(Op::Div, per(scale), per(rec.at(Stat::Lipschitz)), &eps)?;
    s.map(Op::Mul, per(&eps), num(p.number("smoothing")?), &eps)?;
    s.map(Op::Mul, per(&eps), per(&eps), &eps)?;
    s.copy(i.x_init.unwrap_or(&b), x)?;

    let bank = bank(p)?;
    let mut q = Penalty {
        lam,
        eps,
        taps: s.weights(&bank.taps())?,
        free: match p.flag("threshold_approximation")? {
            true => (0, 0),
            false => bank.coarse(g.h, g.w)?,
        },
        bank,
        plane,
        w: s.vector(packed(n))?,
        tmp: s.vector(n)?,
    };
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    s.dot(&b, &b, &gate.reference2)?;
    let mut f = State::new(s, n)?;
    f.renew(s, &mut a, &mut q, (x, &b))?;
    f.gradient(s, &mut q, &gate)?;
    for _ in 0..gate.left(rule.max_iter) {
        f.advance(s, &mut a, &mut q, &gate, x)?;
        if gate.due_next() {
            f.renew(s, &mut a, &mut q, (x, &b))?;
        }
        f.gradient(s, &mut q, &gate)?;
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    rec.gate(s, &gate)?;
    rec.objective(s, &mut a, (&*x, i.y), None)?;
    s.copy(x, &mut f.c)?;
    q.wavelet(s, false, &mut f.c)?;
    q.value(s, &f.c, &f.part)?;
    let j = rec.at(Stat::Objective);
    s.map(Op::Add, per(j), per(&f.part), j)
}
