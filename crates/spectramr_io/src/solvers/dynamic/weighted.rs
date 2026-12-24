//! The weighted system all methods of the lane solve: with `x = x_ref + F^H W q`,
//! `(W F A^H A F^H W + lam) q = W F (b - A^H A x_ref)`. `F` has orthonormal rows.

use super::along::Along;
use super::{Ops, packed};
use crate::core::error::Result;
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::space::{num, per};

/// `b -= A^H A x_ref`: the right-hand side of the rest `x - x_ref`.
pub fn about<S: Ops>(
    s: &S,
    a: &mut Sense<S>,
    x_ref: Option<&S::Vector>,
    tmp: &mut S::Vector,
    b: &mut S::Vector,
) -> Result<()> {
    let Some(r) = x_ref else {
        return Ok(());
    };
    a.normal(s, r, tmp)?;
    s.axpby(num(-1.0), tmp, num(1.0), b)
}

pub struct Weighted<S: Ops> {
    pub a: Sense<S>,
    /// `None` for the identity.
    f: Option<Along<S>>,
    /// [`packed`] weights.
    pub w: S::Vector,
    pub lam: S::Scalars,
    u: S::Vector,
    x: S::Vector,
    g: S::Vector,
}

impl<S: Ops> Weighted<S> {
    pub fn new(s: &S, a: Sense<S>, f: Option<Along<S>>, lam: S::Scalars) -> Result<Self> {
        let n = a.image_len();
        let c = f.as_ref().map_or(n, |f| f.len());
        Ok(Weighted {
            w: s.vector(packed(c))?,
            u: s.vector(c)?,
            x: s.vector(if f.is_some() { n } else { 0 })?,
            g: s.vector(n)?,
            a,
            f,
            lam,
        })
    }

    /// `c = F x`.
    pub fn analyse(&self, s: &S, x: &S::Vector, c: &mut S::Vector) -> Result<()> {
        match &self.f {
            Some(f) => f.analyse(s, x, c),
            None => s.copy(x, c),
        }
    }

    /// `x = F^H c`.
    pub fn synthesise(&self, s: &S, c: &S::Vector, x: &mut S::Vector) -> Result<()> {
        match &self.f {
            Some(f) => f.synthesise(s, c, x),
            None => s.copy(c, x),
        }
    }

    /// `y = W x`.
    pub fn weigh(&self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        s.weigh_add(&self.w, x, num(0.0), x, y)
    }

    /// The matrix of the system.
    pub fn normal(&mut self, s: &S, q: &S::Vector, out: &mut S::Vector) -> Result<()> {
        s.weigh_add(&self.w, q, num(0.0), q, &mut self.u)?;
        let Some(f) = &self.f else {
            self.a.normal(s, &self.u, &mut self.g)?;
            return s.weigh_add(&self.w, &self.g, per(&self.lam), q, out);
        };
        f.synthesise(s, &self.u, &mut self.x)?;
        self.a.normal(s, &self.x, &mut self.g)?;
        f.analyse(s, &self.g, &mut self.u)?;
        s.weigh_add(&self.w, &self.u, per(&self.lam), q, out)
    }
}
