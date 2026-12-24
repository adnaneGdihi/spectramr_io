//! `1/2 ||A x - y||^2 + lam sum sqrt(|D Psi x|^2 + eps)` by descent along a [`Direction`] with the
//! closed-form step `-<g, d> / (<d, A^H A d> + lam sum |e|^2 / sqrt(|c|^2 + eps))`,
//! `c = D Psi x`, `e = D Psi d`: the minimiser along `d` of the quadratic that touches the objective
//! at `x` and lies above it (Labat and Idier 2008). It never increases the objective and needs no
//! trial step, so nothing is read back.
//!
//! Test: `||g|| <= tol ||A^H y||` with `g` taken from `x` itself in the rounds that test.

use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::dynamic::{Smooth, packed};
use crate::solvers::methods::l1_wavelet::bank;
use crate::solvers::methods::{Inputs, Record, Stat, absolute, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::wavelet::Details;
use crate::solvers::space::{Norm, Op, Space, neg, num, per};

pub const SMOOTH: &[ParamSpec] = &[ParamSpec {
    name: "smoothing",
    ty: Ty::Number,
    default: Default::Number(1e-3),
    must: Must::Above(0.0),
    doc: "sqrt(eps) relative to max |A^H y| / ||A||^2. Smaller is closer to L1 and needs more \
          iterations: 1e-2, 1e-3 and 1e-4 end 5 %, 0.5 % and 0.05 % above the L1 minimum on a \
          64 x 64 phantom, after about 30, 100 and 500. Rounding moves the image by up to 1e-3 of \
          its peak at 1e-3 on in-vivo data, and by 4e-6 at 1e-2.",
}];

/// How the next direction follows from the gradients. It must descend: `<g, d> <= 0`.
pub trait Direction<S: Space> {
    /// `d` after a step `step d`, from the gradient `g`, its squared norm and the one before, `old`.
    /// All of them are 0 in the first round but `g`.
    fn turn(
        &mut self,
        s: &S,
        g: (&S::Vector, &S::Scalars),
        old: &S::Vector,
        step: &S::Scalars,
        d: &mut S::Vector,
    ) -> Result<()>;
}

/// `lam sum sqrt(|D Psi x|^2 + eps)`.
struct Penalty<S: Backend> {
    lam: S::Scalars,
    eps: S::Scalars,
    details: Details<S>,
    /// `1 / sqrt(|c|^2 + eps)`, packed, 0 on the free band. `levels >= 1` makes the planes even, so
    /// none of it is padding.
    w: S::Vector,
}

impl<S: Backend> Penalty<S> {
    fn weigh(&mut self, s: &S, kind: Smooth, c: &S::Vector) -> Result<()> {
        let d = &self.details;
        s.smooth_power(kind, &self.eps, d.plane, d.free, c, &mut self.w)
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
    /// The direction, `A^H A d` and `Psi d`.
    d: S::Vector,
    nd: S::Vector,
    e: S::Vector,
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
            d: v()?,
            nd: v()?,
            e: v()?,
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
        q.details.apply(s, false, &mut self.c)
    }

    /// `g` at `x`, its squared norm into the gate.
    fn gradient(&mut self, s: &S, q: &mut Penalty<S>, gate: &Gate<S>) -> Result<()> {
        std::mem::swap(&mut self.g, &mut self.old);
        q.weigh(s, Smooth::Weight, &self.c)?;
        s.weigh_add(&q.w, &self.c, num(0.0), &self.c, &mut self.g)?;
        q.details.apply(s, true, &mut self.g)?;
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
        way: &mut impl Direction<S>,
        x: &mut S::Vector,
    ) -> Result<()> {
        let (part, step) = (&self.part, &self.step);
        way.turn(s, (&self.g, &gate.size2), &self.old, step, &mut self.d)?;

        a.normal(s, &self.d, &mut self.nd)?;
        s.copy(&self.d, &mut self.e)?;
        q.details.apply(s, false, &mut self.e)?;
        // The next gradient overwrites `old`.
        s.weigh_add(&q.w, &self.e, num(0.0), &self.e, &mut self.old)?;
        s.dot(&self.e, &self.old, step)?;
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

/// Solves a call that declares the weight, [`SMOOTH`] and the wavelet's options.
pub fn descend<S: Backend, D: Direction<S>>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
    way: impl FnOnce(&S, usize) -> Result<D>,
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

    let mut q = Penalty {
        lam,
        eps,
        details: Details::new(s, bank(p)?, plane, n, p.flag("threshold_approximation")?)?,
        w: s.vector(packed(n))?,
    };
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    s.dot(&b, &b, &gate.reference2)?;
    let mut f = State::new(s, n)?;
    let mut way = way(s, n)?;
    f.renew(s, &mut a, &mut q, (x, &b))?;
    f.gradient(s, &mut q, &gate)?;
    for _ in 0..gate.left(rule.max_iter) {
        f.advance(s, &mut a, &mut q, &gate, &mut way, x)?;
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
    // The last round tested, so `c` is of `x` itself.
    q.value(s, &f.c, &f.part)?;
    let j = rec.at(Stat::Objective);
    s.map(Op::Add, per(j), per(&f.part), j)
}
