//! Primal-dual splitting of `1/2 ||A x - y||^2 + sum_i g_i(K_i x) + h(x)`.
//!
//! PDHG (Chambolle and Pock 2011, `theta = 1`), one dual `u` for the data and `v_i` per term:
//! `u+ = (u + sigma (A xb - y)) / (1 + sigma)`, `v_i+ = prox_{sigma g_i*}(v_i + sigma K_i xb)`,
//! `x+ = prox_{tau h}(x - tau (A^H u+ + sum K_i^H v_i+))`, `xb = 2 x+ - x`, with
//! `tau = 0.99 / (sigma (||A||^2 + sum ||K_i||^2))`.
//!
//! From `u = 0` the data dual is `u = A z - c y` with `z+ = (z + sigma xb) / (1 + sigma)` and
//! `c+ = (c + sigma) / (1 + sigma)`, so the image `z` stands for it and `A^H u = A^H A z - c b`
//! is one fused normal operator; `A` alone runs in the rounds that test the residual.
//!
//! Condat-Vu (Condat 2013; Vu 2013) takes the data term by its gradient instead:
//! `x+ = prox_{tau h}(x - tau (A^H (A x - y) + sum K_i^H v_i))`,
//! `v_i+ = prox_{sigma g_i*}(v_i + sigma K_i (2 x+ - x))`,
//! `tau = 0.99 / (||A||^2 / 2 + sigma sum ||K_i||^2)`.
//!
//! Test: the primal-dual residual `sqrt(||p||^2 + sum ||d||^2) <= tol ||A^H y||` with
//! `dx = x - x+`, `p = dx / tau - (A^H du + sum K_i^H dv_i)` (Condat-Vu: `A^H A dx` in place of
//! `A^H du`), `d = du / sigma - A dx` and `dv_i / sigma - K_i dx` (Goldstein et al. 2013).

use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::ops::Operator;
use super::super::space::{Coef, Op, Space, neg, num, per};
use super::Set;
use super::terms::Term;
use crate::core::error::Result;
use crate::solvers::Backend;

pub const PDHG: Algorithm = Algorithm {
    name: "pdhg",
    takes: Takes::AnyPair,
};
pub const CONDAT_VU: Algorithm = Algorithm {
    name: "condat_vu",
    takes: Takes::AnyPair,
};

/// `h`, the indicator of a set of images.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    None,
    Set(Set),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub rule: Rule,
    pub sigma: f64,
    /// Condat-Vu: the data term by its gradient.
    pub gradient: bool,
    pub constraint: Constraint,
}

/// One term's dual, the previous one and `K` of something.
struct Dual<S: Space> {
    v: S::Vector,
    old: S::Vector,
    k: S::Vector,
}

/// `u = A z - c y` and the previous `(z, c)`.
struct DataDual<S: Space> {
    z: S::Vector,
    c: f64,
    old: (S::Vector, f64),
    /// `A` of something, and `M y`.
    ax: S::Vector,
    my: S::Vector,
}

/// The state between two iterations; the iterate is `x`.
pub struct Pdhg<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    o: Options,
    next: S::Vector,
    bar: S::Vector,
    /// `A^H u + sum K_i^H v_i` (Condat-Vu: without the data term) and the previous one.
    g: S::Vector,
    old: S::Vector,
    image: S::Vector,
    /// PDHG's data dual; none for Condat-Vu.
    data: Option<DataDual<S>>,
    /// `A^H y`.
    b: S::Vector,
    duals: Vec<Dual<S>>,
    tau: S::Scalars,
    sigma: S::Scalars,
    size: S::Scalars,
    part: S::Scalars,
}

impl<S: Backend> Pdhg<S> {
    /// The start at `x0` with zero duals. `lipschitz` is `>= ||A||^2`, `b = A^H y` and `my` the
    /// data as the operator weighs it.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        s: &S,
        o: Options,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
        lipschitz: &S::Scalars,
        b: &S::Vector,
        my: S::Vector,
        x0: &S::Vector,
    ) -> Result<Self> {
        let n = a.image_len();
        let mut duals = Vec::with_capacity(terms.len());
        let mut norm = 0.0;
        for t in terms.iter() {
            let m = t.dual_len();
            norm += t.norm2();
            duals.push(Dual {
                v: s.vector(m)?,
                old: s.vector(m)?,
                k: s.vector(m)?,
            });
        }
        let data = match o.gradient {
            true => None,
            false => Some(DataDual {
                z: s.vector(n)?,
                c: 0.0,
                old: (s.vector(n)?, 0.0),
                ax: s.vector(a.data_len())?,
                my,
            }),
        };
        let mut p = Pdhg {
            gate: Gate::new(s, o.rule)?,
            x: s.vector(n)?,
            next: s.vector(n)?,
            bar: s.vector(n)?,
            g: s.vector(n)?,
            old: s.vector(n)?,
            image: s.vector(n)?,
            b: s.vector(n)?,
            data,
            duals,
            tau: s.scalars(0.0)?,
            sigma: s.scalars(o.sigma)?,
            size: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
            o,
        };
        s.copy(b, &mut p.b)?;
        s.copy(x0, &mut p.x)?;
        s.copy(x0, &mut p.bar)?;
        // 1 / tau, then tau.
        let (share, weight) = match o.gradient {
            true => (0.5, o.sigma * norm),
            false => (o.sigma, o.sigma * norm),
        };
        let bound = Coef {
            k: share,
            s: Some(lipschitz),
        };
        s.map(Op::Add, bound, num(weight), &p.tau)?;
        s.map(Op::Div, num(0.99), per(&p.tau), &p.tau)?;
        s.dot(b, b, &p.gate.reference2)?;
        Ok(p)
    }

    pub fn step(&self) -> &S::Scalars {
        &self.tau
    }

    /// Up to `n` more iterations; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
    ) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            // The residual reads the previous duals, which only its rounds keep.
            let due = self.gate.due_next();
            if !self.o.gradient {
                self.ascend(s, terms, due)?;
            }
            self.descend(s, a, terms)?;
            self.accept(s)?;
            // PDHG extrapolates for the next dual step, Condat-Vu for this one's.
            if self.o.gradient {
                s.extrapolate(&self.next, &self.x, num(1.0), &mut self.bar)?;
                self.ascend(s, terms, due)?;
            }
            if due {
                self.residual(s, a, terms)?;
            }
            if !self.o.gradient {
                s.extrapolate(&self.next, &self.x, num(1.0), &mut self.bar)?;
            }
            std::mem::swap(&mut self.x, &mut self.next);
            if !self.gate.round(s, |_, _| Ok(()))? {
                return Ok(false);
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// The dual step at `bar`.
    fn ascend(&mut self, s: &S, terms: &mut [&mut dyn Term<S>], keep: bool) -> Result<()> {
        let sigma = self.o.sigma;
        if let Some(u) = &mut self.data {
            if keep {
                s.copy(&u.z, &mut u.old.0)?;
                u.old.1 = u.c;
            }
            let part = 1.0 / (1.0 + sigma);
            s.axpby(num(sigma * part), &self.bar, num(part), &mut u.z)?;
            u.c = part * (u.c + sigma);
        }
        for (d, t) in self.duals.iter_mut().zip(&mut *terms) {
            if keep {
                s.copy(&d.v, &mut d.old)?;
            }
            t.analyse(s, &self.bar, &mut d.k)?;
            s.axpby(num(sigma), &d.k, num(1.0), &mut d.v)?;
            t.dual_prox(s, &self.sigma, &mut d.v)?;
        }
        Ok(())
    }

    /// `g` of the duals, then `next = prox_{tau h}(x - tau (g + gradient))`.
    fn descend(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
    ) -> Result<()> {
        std::mem::swap(&mut self.g, &mut self.old);
        match &self.data {
            Some(u) => {
                a.normal(s, &u.z, &mut self.g)?;
                s.axpby(num(-u.c), &self.b, num(1.0), &mut self.g)?;
            }
            None => s.zero(&mut self.g)?,
        }
        for (d, t) in self.duals.iter_mut().zip(&mut *terms) {
            t.synthesise(s, &d.v, &mut self.image)?;
            s.axpby(num(1.0), &self.image, num(1.0), &mut self.g)?;
        }
        s.copy(&self.x, &mut self.next)?;
        s.axpby(neg(&self.tau), &self.g, num(1.0), &mut self.next)?;
        if self.o.gradient {
            a.normal(s, &self.x, &mut self.image)?;
            s.axpby(num(-1.0), &self.b, num(1.0), &mut self.image)?;
            s.axpby(neg(&self.tau), &self.image, num(1.0), &mut self.next)?;
        }
        match self.o.constraint {
            Constraint::None => Ok(()),
            Constraint::Set(set) => s.project(set, None, &mut self.next),
        }
    }

    /// Ends the items whose new iterate is not finite and holds every ended one.
    fn accept(&mut self, s: &S) -> Result<()> {
        s.dot(&self.next, &self.next, &self.size)?;
        self.gate.finite(s, &self.size)?;
        s.hold(&self.gate.active, &self.x, &mut self.next)
    }

    /// The primal-dual residual of the active items into the gate.
    fn residual(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        terms: &mut [&mut dyn Term<S>],
    ) -> Result<()> {
        let sigma = self.o.sigma;
        // dx in `bar`, which the next extrapolation rewrites.
        s.copy(&self.x, &mut self.bar)?;
        s.axpby(num(-1.0), &self.next, num(1.0), &mut self.bar)?;
        let (size, part) = (&self.size, &self.part);
        s.map(Op::Add, num(0.0), num(0.0), size)?;
        if let Some(u) = &mut self.data {
            // du / sigma - A dx = A ((z_old - z) / sigma - dx) - (c_old - c) / sigma y.
            s.copy(&self.bar, &mut self.image)?;
            s.axpby(num(1.0 / sigma), &u.old.0, num(-1.0), &mut self.image)?;
            s.axpby(num(-1.0 / sigma), &u.z, num(1.0), &mut self.image)?;
            a.forward(s, &self.image, &mut u.ax)?;
            s.axpby(num((u.c - u.old.1) / sigma), &u.my, num(1.0), &mut u.ax)?;
            s.dot(&u.ax, &u.ax, part)?;
            s.map(Op::Add, per(size), per(part), size)?;
        }
        for (d, t) in self.duals.iter_mut().zip(&mut *terms) {
            t.analyse(s, &self.bar, &mut d.k)?;
            s.axpby(num(1.0 / sigma), &d.old, num(-1.0), &mut d.k)?;
            s.axpby(num(-1.0 / sigma), &d.v, num(1.0), &mut d.k)?;
            s.dot(&d.k, &d.k, part)?;
            s.map(Op::Add, per(size), per(part), size)?;
        }
        // p = dx / tau - (g_old - g), or dx / tau - A^H A dx - sum K^H dv, in `old`.
        match self.o.gradient {
            false => s.axpby(num(1.0), &self.g, num(-1.0), &mut self.old)?,
            true => {
                a.normal(s, &self.bar, &mut self.old)?;
                s.scale(num(-1.0), &mut self.old)?;
                for (d, t) in self.duals.iter_mut().zip(&mut *terms) {
                    s.axpby(num(-1.0), &d.v, num(1.0), &mut d.old)?;
                    t.synthesise(s, &d.old, &mut self.image)?;
                    s.axpby(num(-1.0), &self.image, num(1.0), &mut self.old)?;
                }
            }
        }
        s.map(Op::Div, num(1.0), per(&self.tau), part)?;
        s.axpby(per(part), &self.bar, num(1.0), &mut self.old)?;
        s.dot(&self.old, &self.old, part)?;
        s.map(Op::Add, per(size), per(part), size)?;
        // An ended item keeps the size it ended with.
        let g = &self.gate;
        s.map(Op::Gate, per(size), per(&g.active), size)?;
        s.map(Op::Sub, num(1.0), per(&g.active), part)?;
        s.map(Op::Gate, per(&g.size2), per(part), &g.size2)?;
        s.map(Op::Add, per(&g.size2), per(size), &g.size2)
    }
}
