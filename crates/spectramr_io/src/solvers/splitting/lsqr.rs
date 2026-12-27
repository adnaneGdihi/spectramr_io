//! LSQR (Paige and Saunders 1982) for `min 1/2 ||A x - y||^2 + mu/2 ||x||^2`: the iterates of CG
//! on the normal equations in exact arithmetic, from `A` and `A^H` applied separately.
//!
//! Test: `||A^H y + mu x_ref - (A^H A + mu) x|| <= tol ||A^H y||`, computed from the iterate on test
//! iterations.

use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::ops::Operator;
use super::super::space::{Op, Space, neg, num, per};
use crate::core::error::Result;

pub const LSQR: Algorithm = Algorithm {
    name: "lsqr",
    takes: Takes::Quadratic,
};

/// The Golub-Kahan bidiagonalisation `beta u = A v - alpha u`, `alpha v = A^H u - beta v` and the
/// normal residual of an iterate, which LSQR and LSMR share.
pub struct Bidiagonal<S: Space> {
    u: S::Vector,
    pub v: S::Vector,
    data: S::Vector,
    image: S::Vector,
    /// `A^H y + mu x_ref`, which the normal residual is taken against.
    target: S::Vector,
    pub mu: S::Scalars,
    pub alpha: S::Scalars,
    pub beta: S::Scalars,
    spare: S::Scalars,
}

impl<S: Space> Bidiagonal<S> {
    /// From the data `u0`, with the first `u` and `v`.
    pub fn start(
        s: &S,
        a: &mut impl Operator<S>,
        u0: S::Vector,
        (mu, target): (&S::Scalars, S::Vector),
    ) -> Result<Self> {
        let n = a.image_len();
        let mut f = Bidiagonal {
            u: u0,
            v: s.vector(n)?,
            data: s.vector(a.data_len())?,
            image: s.vector(n)?,
            target,
            mu: s.scalars(0.0)?,
            alpha: s.scalars(0.0)?,
            beta: s.scalars(0.0)?,
            spare: s.scalars(0.0)?,
        };
        s.map(Op::Add, per(mu), num(0.0), &f.mu)?;
        normalise(s, &mut f.u, &f.beta, &f.spare)?;
        a.adjoint(s, &f.u, &mut f.v)?;
        normalise(s, &mut f.v, &f.alpha, &f.spare)?;
        Ok(f)
    }

    pub fn next(&mut self, s: &S, a: &mut impl Operator<S>) -> Result<()> {
        a.forward(s, &self.v, &mut self.data)?;
        s.axpby(num(1.0), &self.data, neg(&self.alpha), &mut self.u)?;
        normalise(s, &mut self.u, &self.beta, &self.spare)?;
        a.adjoint(s, &self.u, &mut self.image)?;
        s.axpby(num(1.0), &self.image, neg(&self.beta), &mut self.v)?;
        normalise(s, &mut self.v, &self.alpha, &self.spare)
    }

    /// `||target - (A^H A + mu) x||^2` of the active items into the gate; `spare` is scratch.
    pub fn residual(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        x: &S::Vector,
        (g, spare): (&Gate<S>, &S::Scalars),
    ) -> Result<()> {
        a.normal(s, x, &mut self.image)?;
        s.axpby(per(&self.mu), x, num(1.0), &mut self.image)?;
        s.axpby(num(-1.0), &self.target, num(1.0), &mut self.image)?;
        s.dot(&self.image, &self.image, &self.spare)?;
        g.keep(s, &self.spare, spare)
    }

    /// The gate's reference and the normal residual `(alpha beta)^2` at the start, tested.
    pub fn first(&self, s: &S, g: &Gate<S>, reference2: &S::Scalars) -> Result<()> {
        s.map(Op::Add, per(reference2), num(0.0), &g.reference2)?;
        s.map(Op::Mul, per(&self.alpha), per(&self.beta), &g.size2)?;
        s.map(Op::Mul, per(&g.size2), per(&g.size2), &g.size2)?;
        g.judge(s, |_, _| Ok(()))
    }
}

/// `v /= ||v||` and `||v||` into `norm`; a zero vector stays.
fn normalise<S: Space>(
    s: &S,
    v: &mut S::Vector,
    norm: &S::Scalars,
    tmp: &S::Scalars,
) -> Result<()> {
    s.dot(v, v, norm)?;
    s.map(Op::Sqrt, per(norm), num(0.0), norm)?;
    s.map(Op::Div, num(1.0), per(norm), tmp)?;
    s.scale(per(tmp), v)
}

/// The state between two iterations; the iterate is the caller's `x`.
pub struct Lsqr<S: Space> {
    pub gate: Gate<S>,
    bi: Bidiagonal<S>,
    w: S::Vector,
    phibar: S::Scalars,
    rhobar: S::Scalars,
    /// `rho1`, `c1`, `rho`, `c`, `s`, `theta`, `phi`.
    q: [S::Scalars; 7],
    one: S::Scalars,
}

impl<S: Space> Lsqr<S> {
    /// The start for data `u0 = M (y - A x)` at the caller's `x`, damped by `mu` per item.
    pub fn start(
        s: &S,
        rule: Rule,
        a: &mut impl Operator<S>,
        u0: S::Vector,
        (mu, reference2, target): (&S::Scalars, &S::Scalars, S::Vector),
    ) -> Result<Self> {
        let mut f = Lsqr {
            gate: Gate::new(s, rule)?,
            w: s.vector(a.image_len())?,
            bi: Bidiagonal::start(s, a, u0, (mu, target))?,
            phibar: s.scalars(0.0)?,
            rhobar: s.scalars(0.0)?,
            q: [
                s.scalars(0.0)?,
                s.scalars(0.0)?,
                s.scalars(0.0)?,
                s.scalars(0.0)?,
                s.scalars(0.0)?,
                s.scalars(0.0)?,
                s.scalars(0.0)?,
            ],
            one: s.scalars(0.0)?,
        };
        s.copy(&f.bi.v, &mut f.w)?;
        s.map(Op::Add, per(&f.bi.beta), num(0.0), &f.phibar)?;
        s.map(Op::Add, per(&f.bi.alpha), num(0.0), &f.rhobar)?;
        f.bi.first(s, &f.gate, reference2)?;
        Ok(f)
    }

    /// Up to `n` more iterations; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        a: &mut impl Operator<S>,
        x: &mut S::Vector,
    ) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            self.bi.next(s, a)?;
            self.rotate(s, x)?;
            // The recurrence's residual drifts in float32, so a test reads the iterate's own.
            if self.gate.due_next() {
                self.bi.residual(s, a, x, (&self.gate, &self.q[6]))?;
            }
            if !self.gate.round(s, |_, _| Ok(()))? {
                return Ok(false);
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// The damping rotation and the one that removes `beta`, then the step of `x` and `w`.
    fn rotate(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let [rho1, c1, rho, c, sn, theta, phi] = &self.q;
        let (alpha, beta) = (&self.bi.alpha, &self.bi.beta);
        let (phibar, rhobar, tmp) = (&self.phibar, &self.rhobar, &self.one);
        s.map(Op::Mul, per(rhobar), per(rhobar), rho1)?;
        s.map(Op::Add, per(rho1), per(&self.bi.mu), rho1)?;
        s.map(Op::Sqrt, per(rho1), num(0.0), rho1)?;
        s.map(Op::Div, per(rhobar), per(rho1), c1)?;
        s.map(Op::Mul, per(phibar), per(c1), phibar)?;
        s.map(Op::Mul, per(rho1), per(rho1), rho)?;
        s.map(Op::Mul, per(beta), per(beta), tmp)?;
        s.map(Op::Add, per(rho), per(tmp), rho)?;
        s.map(Op::Sqrt, per(rho), num(0.0), rho)?;
        s.map(Op::Div, per(rho1), per(rho), c)?;
        s.map(Op::Div, per(beta), per(rho), sn)?;
        s.map(Op::Mul, per(sn), per(alpha), theta)?;
        s.map(Op::Mul, neg(c), per(alpha), rhobar)?;
        s.map(Op::Mul, per(c), per(phibar), phi)?;
        s.map(Op::Mul, per(sn), per(phibar), phibar)?;
        // phi / rho and theta / rho of the active items.
        s.map(Op::Div, per(phi), per(rho), phi)?;
        s.map(Op::Gate, per(phi), per(&self.gate.active), phi)?;
        s.axpby(per(phi), &self.w, num(1.0), x)?;
        s.map(Op::Div, per(theta), per(rho), theta)?;
        s.axpby(num(1.0), &self.bi.v, neg(theta), &mut self.w)?;
        // (phibar alpha c)^2 of the active items.
        let g = &self.gate;
        s.map(Op::Mul, per(phibar), per(alpha), tmp)?;
        s.map(Op::Mul, per(tmp), per(c), tmp)?;
        s.map(Op::Mul, per(tmp), per(tmp), tmp)?;
        s.map(Op::Gate, per(tmp), per(&g.active), tmp)?;
        g.finite(s, tmp)?;
        s.map(Op::Sub, num(1.0), per(&g.active), phi)?;
        s.map(Op::Gate, per(&g.size2), per(phi), &g.size2)?;
        s.map(Op::Add, per(&g.size2), per(tmp), &g.size2)
    }
}
