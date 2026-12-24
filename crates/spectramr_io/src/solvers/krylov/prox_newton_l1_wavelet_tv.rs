//! `prox_newton_l1_wavelet_tv`: the proximal Newton method (Lee, Sun and Saunders 2014) for the
//! composite objective `F(x) = 1/2 ||A x - y||^2 + lam_tv sum sqrt(|D x|^2 + eps) + W(x)`,
//! `W(x) = lam ||D Psi x||_1`: the smooth part, with its smoothed total variation, by its second
//! derivative and the wavelet term by its exact prox.
//!
//! `d = argmin_d <g, d> + 1/2 <d, H d> + W(x + d)` by `inner` FISTA iterations, `H = A^H A +
//! lam_tv D^H phi''(D x) D`. The step is 1 where it gives the decrease
//! `F(x + d) - F(x) <= 1e-4 Delta`, `Delta = <g, d> + W(x + d) - W(x)`, else
//! `min(1, -Delta / <d, M d>)` with the curvature `M >= H` of the quadratic that lies above `F`:
//! the objective never rises beyond rounding and no trial step is read back.
//!
//! Test: the gradient mapping `L ||x - prox(x - g / L)|| <= tol ||A^H y||`, `L = ||A||^2`.

use super::bands::Curve;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, bank, levels_fit};
use crate::solvers::methods::sparse::WEIGHT;
use crate::solvers::methods::{Inputs, Record, Stat, absolute, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::reg::wavelet::{self, L1Wavelet};
use crate::solvers::reg::{Prox as _, Split as _};
use crate::solvers::space::{Coef, Norm, Op, Space, neg, num, per};
use crate::solvers::splitting::tv::{self, Tv};

const NEWTON: Algorithm = Algorithm {
    name: "prox_newton",
    takes: Takes::AnyPair,
};
/// `tv::PAIR` with its norm smoothed.
const SMOOTHED: crate::solvers::reg::Pair = crate::solvers::reg::Pair {
    g: "smoothed_l21",
    ..tv::PAIR
};
const STOP: &[ParamSpec] = &{
    let mut p = stop(20, 1e-3, 1e-5);
    p[2].default = Default::Int(1);
    p
};
const NEWTON_OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "lam_tv",
        ty: Ty::Number,
        default: Default::Number(0.002),
        must: Must::AtLeast(0.0),
        doc: "The weight of the total variation, scaled as lam is.",
    },
    ParamSpec {
        name: "smoothing",
        ty: Ty::Number,
        default: Default::Number(1e-2),
        must: Must::Above(0.0),
        doc: "sqrt(eps) of the total variation relative to max |A^H y| / ||A||^2.",
    },
    ParamSpec {
        name: "inner",
        ty: Ty::Int,
        default: Default::Int(30),
        must: Must::AtLeast(1.0),
        doc: "FISTA iterations, one A^H A each, for a Newton direction.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "prox_newton_l1_wavelet_tv",
    doc: "Compressed-sensing SENSE with a wavelet L1 norm and a smoothed isotropic total \
          variation, by proximal Newton steps with an inner FISTA. Few outer iterations of inner + 2 \
          applications of A^H A each; it needs smoothing > 0.",
    citation: "Lee, Sun and Saunders, SIAM J Optim 24:1420 (2014); Lustig et al., Magn Reson Med \
               58:1182 (2007)",
    family: Family::Proximal,
    algorithm: NEWTON,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR, SMOOTHED],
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
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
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
    params: &[WEIGHT, NEWTON_OPTIONS, WAVELET, STOP],
    refuse: levels_fit,
};

struct State<S: Space> {
    a: Sense<S>,
    tv: Tv<S>,
    w: L1Wavelet<S>,
    lam: S::Scalars,
    eps: S::Scalars,
    /// `||A||^2` and its inverse.
    top: S::Scalars,
    whole: S::Scalars,
    /// `A^H A x - A^H y`, `D x` and the gradient.
    r: S::Vector,
    u: S::Vector,
    g: S::Vector,
    /// The step of the inner iteration.
    tau: S::Scalars,
    z: S::Vector,
    v: S::Vector,
    next: S::Vector,
    d: S::Vector,
    nd: S::Vector,
    du: S::Vector,
    /// Two scratches of the length of `u`.
    p: S::Vector,
    q: S::Vector,
    c: [S::Scalars; 6],
}

impl<S: Backend> State<S> {
    /// `out = A^H A v + lam_tv D^H phi''(D x) D v`.
    fn hessian(&mut self, s: &S) -> Result<()> {
        self.a.normal(s, &self.d, &mut self.nd)?;
        self.tv.analyse(s, &self.d, &mut self.p)?;
        s.curve(Curve::Hessian, &self.eps, &self.u, &self.p, &mut self.q)?;
        self.tv.synthesise(s, &self.q, &mut self.next)?;
        s.axpby(per(&self.lam), &self.next, num(1.0), &mut self.nd)
    }

    fn renew(&mut self, s: &S, x: &S::Vector, b: &S::Vector) -> Result<()> {
        self.a.normal(s, x, &mut self.r)?;
        s.axpby(num(-1.0), b, num(1.0), &mut self.r)?;
        self.tv.analyse(s, x, &mut self.u)
    }

    /// `g` and the gradient mapping's squared norm, into the gate.
    fn gradient(&mut self, s: &S, x: &S::Vector, gate: &Gate<S>) -> Result<()> {
        s.curve(Curve::Weight, &self.eps, &self.u, &self.u, &mut self.p)?;
        self.tv.synthesise(s, &self.p, &mut self.g)?;
        s.axpby(num(1.0), &self.r, per(&self.lam), &mut self.g)?;
        s.axpbz(num(1.0), x, neg(&self.whole), &self.g, &mut self.next)?;
        self.w.prox(s, &self.whole, &mut self.next)?;
        let [a, b, ..] = &self.c;
        s.dot_diff((x, &self.next), (x, &self.next), a)?;
        s.map(Op::Mul, per(a), per(&self.top), a)?;
        s.map(Op::Mul, per(a), per(&self.top), a)?;
        gate.sized(s, a, b)
    }

    /// `d`, by `inner` FISTA iterations from 0.
    fn direction(&mut self, s: &S, x: &S::Vector, inner: usize) -> Result<()> {
        s.curve(Curve::Peak, &self.eps, &self.u, &self.u, &mut self.p)?;
        let [a, ..] = &self.c;
        s.measure(Norm::Peak, (1, 1), (0, 0), &self.p, a)?;
        s.map(Op::Mul, per(a), per(&self.lam), a)?;
        s.map(Op::Mul, per(a), num(self.tv.norm2()), a)?;
        s.map(Op::Add, per(a), per(&self.top), a)?;
        s.map(Op::Div, num(1.0), per(a), &self.tau)?;
        s.copy(x, &mut self.z)?;
        s.copy(x, &mut self.v)?;
        let mut t = 1.0f64;
        for _ in 0..inner {
            // v = prox(z - tau (g + H (z - x))).
            s.axpbz(num(1.0), &self.z, num(-1.0), x, &mut self.d)?;
            self.hessian(s)?;
            s.axpby(num(1.0), &self.g, num(1.0), &mut self.nd)?;
            s.axpbz(num(1.0), &self.z, neg(&self.tau), &self.nd, &mut self.next)?;
            self.w.prox(s, &self.tau, &mut self.next)?;
            let up = (1.0 + (1.0 + 4.0 * t * t).sqrt()) / 2.0;
            s.extrapolate(&self.next, &self.v, num((t - 1.0) / up), &mut self.z)?;
            std::mem::swap(&mut self.next, &mut self.v);
            t = up;
        }
        s.axpbz(num(1.0), &self.v, num(-1.0), x, &mut self.d)
    }

    /// `x + t d`, with `r` and `u` by recurrence. An ended item takes a step of 0.
    fn step(&mut self, s: &S, gate: &Gate<S>, x: &mut S::Vector) -> Result<()> {
        let [delta, model, rise, part, small, t] = &self.c;
        self.a.normal(s, &self.d, &mut self.nd)?;
        self.tv.analyse(s, &self.d, &mut self.du)?;
        // delta = <g, d> + W(x + d) - W(x); v = x + d.
        self.w.value(s, &self.v, delta)?;
        self.w.value(s, x, part)?;
        s.map(Op::Sub, per(delta), per(part), delta)?;
        s.map(Op::Add, per(delta), num(0.0), rise)?;
        s.dot(&self.g, &self.d, part)?;
        s.map(Op::Add, per(delta), per(part), delta)?;
        // rise = F(x + d) - F(x) and model = <d, M d>.
        s.dot(&self.d, &self.nd, model)?;
        s.map(
            Op::Add,
            per(rise),
            Coef {
                k: 0.5,
                s: Some(model),
            },
            rise,
        )?;
        s.dot(&self.r, &self.d, part)?;
        s.map(Op::Add, per(rise), per(part), rise)?;
        s.axpbz(num(1.0), &self.u, num(1.0), &self.du, &mut self.p)?;
        for (sign, u) in [(1.0, &self.p), (-1.0, &self.u)] {
            s.curve(Curve::Root, &self.eps, u, u, &mut self.q)?;
            s.dot(&self.q, &self.q, part)?;
            s.map(Op::Mul, per(part), per(&self.lam), part)?;
            s.map(
                Op::Add,
                per(rise),
                Coef {
                    k: sign,
                    s: Some(part),
                },
                rise,
            )?;
        }
        s.curve(Curve::Weight, &self.eps, &self.u, &self.du, &mut self.q)?;
        s.dot(&self.du, &self.q, part)?;
        s.map(Op::Mul, per(part), per(&self.lam), part)?;
        s.map(Op::Add, per(model), per(part), model)?;
        gate.finite(s, model)?;
        // t = 1 where rise <= 1e-4 delta, else min(1, -delta / model).
        s.map(
            Op::Gt,
            per(rise),
            Coef {
                k: 1e-4,
                s: Some(delta),
            },
            small,
        )?;
        s.map(Op::Div, neg(delta), per(model), t)?;
        s.map(Op::Min, per(t), num(1.0), t)?;
        s.map(Op::Max, per(t), num(0.0), t)?;
        s.map(Op::GateOne, per(t), per(small), t)?;
        s.map(Op::Gate, per(t), per(&gate.active), t)?;
        s.axpby(per(t), &self.d, num(1.0), x)?;
        s.axpby(per(t), &self.nd, num(1.0), &mut self.r)?;
        s.axpby(per(t), &self.du, num(1.0), &mut self.u)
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
    let (scale, top) = (rec.at(Stat::DataScale), rec.at(Stat::Lipschitz));
    s.measure(Norm::Peak, plane, (0, 0), &b, scale)?;
    let new = || s.scalars(0.0);
    let (lam, lam_tv, eps, own, whole) = (new()?, new()?, new()?, new()?, new()?);
    absolute(s, p.number("lam")?, p, scale, &lam)?;
    absolute(s, p.number("lam_tv")?, p, scale, &lam_tv)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    s.map(Op::Div, per(scale), per(top), &eps)?;
    s.map(Op::Mul, per(&eps), num(p.number("smoothing")?), &eps)?;
    s.map(Op::Mul, per(&eps), per(&eps), &eps)?;
    s.map(Op::Add, per(top), num(0.0), &own)?;
    s.map(Op::Div, num(1.0), per(top), &whole)?;
    rec.put(s, Stat::Step, per(&whole))?;
    s.copy(i.x_init.unwrap_or(&b), x)?;

    let coarse = p.flag("threshold_approximation")?;
    let vector = || s.vector(n);
    let pair = || s.vector(2 * n);
    let mut f = State {
        a,
        // Only its differences are used, not its weight.
        tv: Tv::new(new()?, plane, n, (true, false)),
        w: L1Wavelet::new(s, lam, bank(p)?, plane, n, coarse)?,
        lam: lam_tv,
        eps,
        top: own,
        whole,
        r: vector()?,
        u: pair()?,
        g: vector()?,
        tau: new()?,
        z: vector()?,
        v: vector()?,
        next: vector()?,
        d: vector()?,
        nd: vector()?,
        du: pair()?,
        p: pair()?,
        q: pair()?,
        c: [new()?, new()?, new()?, new()?, new()?, new()?],
    };
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    s.dot(&b, &b, &gate.reference2)?;
    f.renew(s, x, &b)?;
    f.gradient(s, x, &gate)?;
    let inner = p.count("inner")?;
    for _ in 0..gate.left(rule.max_iter) {
        f.direction(s, x, inner)?;
        f.step(s, &gate, x)?;
        if gate.due_next() {
            f.renew(s, x, &b)?;
        }
        f.gradient(s, x, &gate)?;
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    rec.gate(s, &gate)?;
    let (j, part) = (rec.at(Stat::Objective), &f.c[0]);
    rec.objective(s, &mut f.a, (&*x, i.y), Some(&mut f.w))?;
    s.curve(Curve::Root, &f.eps, &f.u, &f.u, &mut f.q)?;
    s.dot(&f.q, &f.q, part)?;
    s.map(Op::Mul, per(part), per(&f.lam), part)?;
    s.map(Op::Add, per(j), per(part), j)
}
