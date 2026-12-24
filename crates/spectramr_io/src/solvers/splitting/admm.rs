//! ADMM (Gabay and Mercier 1976; Boyd et al. 2011) for `1/2 ||A x - y||^2 + sum_i g_i(K_i x)`,
//! split `z_i = K_i x` with scaled duals `w_i`:
//!
//! `x+ = ` `cg_iter` steps of CG from `x` on
//! `(A^H A + rho sum K^H K) x = A^H y + rho sum K^H (z - w)`,
//! `z_i+ = prox_{g_i / rho}(K_i x+ + w_i)`, `w_i+ = w_i + K_i x+ - z_i+`,
//!
//! `rho` the given one times `||A||^2`. By Moreau's identity `w_i+ = prox_{rho g_i^*}(rho q) / rho`
//! with `q = K_i x+ + w_i`, so a term is asked for its dual prox only. One term and one inner step
//! is split Bregman (Goldstein and Osher 2009).
//!
//! Over-relaxed, `K_i x+` in both updates becomes `alpha K_i x+ + (1 - alpha) z_i`: the
//! Douglas-Rachford iteration of relaxation `alpha` on the dual problem (Gabay 1983; Eckstein and
//! Bertsekas 1992), plain at 1. With the data term split too it is SDMM ([`super::admm_data`]).
//!
//! Test: `sqrt(prim^2 + dual^2 + inner^2) <= tol ||A^H y||`, `prim = ||(K x - z)_i||`,
//! `dual = rho ||sum K^H (z+ - z)||`, `inner` the residual CG left of the `x` system: without it a
//! step that barely moves `x` would pass. Over-relaxed, `z+ - z` in `dual` is
//! `z+ - z - (alpha - 1) (K x+ - z)`, what `rho K^H` leaves of the optimality condition at `x+`.

use super::super::algo::cg::Cg;
use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::ops::Operator;
use super::super::space::{Coef, Op, Space, num, per};
use super::admm_data::DataSplit;
use super::terms::Term;
use crate::core::error::Result;
use crate::solvers::Backend;

pub const ADMM: Algorithm = Algorithm {
    name: "admm",
    takes: Takes::AnyPair,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub rule: Rule,
    pub rho: f64,
    pub cg_iter: usize,
    /// `alpha` in `(0, 2)`.
    pub relaxation: f64,
}

struct Split<S: Space> {
    z: S::Vector,
    w: S::Vector,
    /// The previous `w`, and `K` of something.
    old: S::Vector,
    k: S::Vector,
}

/// The state between two iterations; the iterate is `x`.
pub struct Admm<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    o: Options,
    previous: S::Vector,
    rhs: S::Vector,
    image: S::Vector,
    sum: S::Vector,
    splits: Vec<Split<S>>,
    cg: Option<Cg<S>>,
    data: Option<DataSplit<S>>,
    rho: S::Scalars,
    inverse: S::Scalars,
    size: S::Scalars,
    part: S::Scalars,
}

/// `out = (r A^H A + rho sum K^H K) v`, `r` 1 or the penalty of a split data term.
fn normal<S: Backend>(
    s: &S,
    (a, r): (&mut impl Operator<S>, f64),
    terms: &mut [&mut dyn Term<S>],
    (rho, splits, image): (&S::Scalars, &mut [Split<S>], &mut S::Vector),
    v: &S::Vector,
    out: &mut S::Vector,
) -> Result<()> {
    a.normal(s, v, out)?;
    if r != 1.0 {
        s.scale(num(r), out)?;
    }
    for (p, t) in splits.iter_mut().zip(terms) {
        t.add_normal(s, rho, v, (&mut p.k, image), out)?;
    }
    Ok(())
}

impl<S: Backend> Admm<S> {
    /// The start at `x0` with `z = K x0` and zero duals; `lipschitz >= ||A||^2`, `b = A^H y`.
    pub fn start(
        s: &S,
        o: Options,
        n: usize,
        terms: &mut [&mut dyn Term<S>],
        lipschitz: &S::Scalars,
        b: &S::Vector,
        x0: &S::Vector,
    ) -> Result<Self> {
        let mut splits = Vec::with_capacity(terms.len());
        for t in terms.iter_mut() {
            let m = t.dual_len();
            let mut p = Split {
                z: s.vector(m)?,
                w: s.vector(m)?,
                old: s.vector(m)?,
                k: s.vector(m)?,
            };
            t.analyse(s, x0, &mut p.z)?;
            splits.push(p);
        }
        let mut f = Admm {
            gate: Gate::new(s, o.rule)?,
            x: s.vector(n)?,
            previous: s.vector(n)?,
            rhs: s.vector(n)?,
            image: s.vector(n)?,
            sum: s.vector(n)?,
            splits,
            cg: None,
            data: None,
            rho: s.scalars(0.0)?,
            inverse: s.scalars(0.0)?,
            size: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
            o,
        };
        s.copy(x0, &mut f.x)?;
        let rho = Coef {
            k: o.rho,
            s: Some(lipschitz),
        };
        s.map(Op::Add, rho, num(0.0), &f.rho)?;
        s.map(Op::Div, num(1.0), per(&f.rho), &f.inverse)?;
        s.dot(b, b, &f.gate.reference2)?;
        Ok(f)
    }

    /// Splits the data term too; before [`Admm::prepare`].
    pub fn split_data(&mut self, d: DataSplit<S>) {
        self.data = Some(d);
    }

    pub fn rho(&self) -> &S::Scalars {
        &self.rho
    }

    /// Takes the inner solver's buffers: part of the setup, before the loop.
    pub fn prepare(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
    ) -> Result<()> {
        let inner = Rule::inner(self.o.cg_iter);
        let (rho, splits, image) = (&self.rho, &mut self.splits, &mut self.image);
        let (n, r) = (
            a.image_len(),
            self.data.as_ref().map_or(1.0, |d| d.penalty()),
        );
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
            normal(
                s,
                (&mut *a, r),
                terms,
                (rho, &mut splits[..], image),
                v,
                out,
            )
        };
        self.cg = Some(Cg::start(
            s,
            n,
            inner,
            &mut apply,
            &self.rhs,
            (&self.x, false),
        )?);
        Ok(())
    }

    /// Up to `n` more iterations; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
        b: &S::Vector,
    ) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            // The test reads the true residual of the x system, one more application of it.
            let test = self.gate.due_next();
            self.primal(s, a, terms, b, test)?;
            self.dual(s, a, terms, b, test)?;
            // `dual` has put the residual of the new iterate into `size2`.
            if !self.gate.round(s, |_, _| Ok(()))? {
                return Ok(false);
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// The `x` update; a non-finite result ends its item and every ended one is held.
    fn primal(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
        b: &S::Vector,
        test: bool,
    ) -> Result<()> {
        let r = self.data.as_ref().map_or(1.0, |d| d.penalty());
        match &mut self.data {
            Some(d) => d.target(s, a, b, &mut self.rhs)?,
            None => s.copy(b, &mut self.rhs)?,
        }
        for (p, t) in self.splits.iter_mut().zip(&mut *terms) {
            s.axpbz(num(-1.0), &p.w, num(1.0), &p.z, &mut p.k)?;
            t.synthesise(s, &p.k, &mut self.image)?;
            s.axpby(per(&self.rho), &self.image, num(1.0), &mut self.rhs)?;
        }
        s.copy(&self.x, &mut self.previous)?;
        let Some(cg) = &mut self.cg else {
            return Err(crate::core::error::Error::Runtime(
                "ADMM advanced before prepare".into(),
            ));
        };
        let (rho, splits, image) = (&self.rho, &mut self.splits, &mut self.image);
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
            normal(
                s,
                (&mut *a, r),
                terms,
                (rho, &mut splits[..], image),
                v,
                out,
            )
        };
        cg.restart(s, &mut apply, &self.rhs, (&self.x, false))?;
        cg.advance(s, self.o.cg_iter, &mut apply, &mut self.x)?;
        // The inner residual the test reads is the true one: CG's own at tol 0 is its recurrence's.
        if test {
            cg.restart(s, &mut apply, &self.rhs, (&self.x, false))?;
        }
        s.dot(&self.x, &self.x, &self.size)?;
        self.gate.finite(s, &self.size)?;
        s.hold(&self.gate.active, &self.previous, &mut self.x)
    }

    /// The `z` and `w` updates and, when `measure`, the residual of the active items.
    fn dual(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
        b: &S::Vector,
        measure: bool,
    ) -> Result<()> {
        let alpha = self.o.relaxation;
        let (size, part) = (&self.size, &self.part);
        s.map(Op::Add, num(0.0), num(0.0), size)?;
        s.zero(&mut self.sum)?;
        for (p, t) in self.splits.iter_mut().zip(terms) {
            t.analyse(s, &self.x, &mut p.k)?;
            if alpha != 1.0 {
                s.axpby(num(1.0 - alpha), &p.z, num(alpha), &mut p.k)?;
            }
            s.axpby(num(1.0), &p.w, num(1.0), &mut p.k)?;
            std::mem::swap(&mut p.w, &mut p.old);
            s.copy(&p.k, &mut p.w)?;
            s.scale(per(&self.rho), &mut p.w)?;
            t.dual_prox(s, &self.rho, &mut p.w)?;
            s.scale(per(&self.inverse), &mut p.w)?;
            // z+ = q - w+; k takes z+ - z.
            s.axpby(num(-1.0), &p.w, num(1.0), &mut p.k)?;
            s.axpby(num(-1.0), &p.z, num(1.0), &mut p.k)?;
            s.axpby(num(1.0), &p.k, num(1.0), &mut p.z)?;
            if measure {
                // K x+ - z+ = w+ - w.
                s.axpby(num(1.0), &p.w, num(-1.0), &mut p.old)?;
                // Over-relaxed: alpha (K x+ - z+) = w+ - w + (1 - alpha) (z+ - z).
                if alpha != 1.0 {
                    s.axpby(num(1.0 / alpha - 1.0), &p.k, num(1.0 / alpha), &mut p.old)?;
                    s.axpby(num(1.0 - alpha), &p.old, num(2.0 - alpha), &mut p.k)?;
                }
                t.synthesise(s, &p.k, &mut self.image)?;
                s.axpby(num(1.0), &self.image, num(1.0), &mut self.sum)?;
                s.dot(&p.old, &p.old, part)?;
                s.map(Op::Add, per(size), per(part), size)?;
            }
        }
        if let Some(d) = &mut self.data {
            d.update(s, alpha, &self.x)?;
        }
        if !measure {
            return Ok(());
        }
        s.scale(per(&self.rho), &mut self.sum)?;
        if let Some(d) = &mut self.data {
            let lipschitz = Coef {
                k: 1.0 / self.o.rho,
                s: Some(&self.rho),
            };
            let at = (b, &self.x, alpha);
            d.residual(s, a, at, &mut self.sum, (size, part, lipschitz))?;
        }
        s.dot(&self.sum, &self.sum, part)?;
        s.map(Op::Add, per(size), per(part), size)?;
        if let Some(cg) = &self.cg {
            s.map(Op::Add, per(size), per(&cg.gate.size2), size)?;
        }
        let g = &self.gate;
        g.keep(s, size, part)
    }
}
