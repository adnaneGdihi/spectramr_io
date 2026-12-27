//! Total variation `lam g(D x)`, `D` the forward differences along the rows and columns of every
//! plane: `g` the sum of `sqrt(|D_h x|^2 + |D_w x|^2)` (isotropic) or of `|D_h x| + |D_w x|`.

use super::super::reg::{Pair, Split};
use super::super::space::{Norm, Op, Space, num, per};
use super::terms::Term;
use super::{Along, Group, Stencil};
use crate::core::error::Result;
use crate::solvers::Backend;

pub const PAIR: Pair = Pair {
    g: "l21_or_l1",
    transform: "finite_differences",
    exact_prox: false,
    quadratic: false,
};

/// [`PAIR`] with `sqrt(|D x|^2 + eps)` for the isotropic norm.
pub const SMOOTHED: Pair = Pair {
    g: "smoothed_l21",
    ..PAIR
};

pub struct Tv<S: Space> {
    lam: S::Scalars,
    plane: (usize, usize),
    n: usize,
    isotropic: bool,
    neumann: bool,
}

impl<S: Space> Tv<S> {
    /// On image vectors of `n` elements in `(h, w)` planes.
    pub fn new(
        lam: S::Scalars,
        plane: (usize, usize),
        n: usize,
        (isotropic, neumann): (bool, bool),
    ) -> Self {
        Tv {
            lam,
            plane,
            n,
            isotropic,
            neumann,
        }
    }

    fn difference(&self, along: Along, adjoint: bool) -> Stencil {
        Stencil {
            along,
            adjoint,
            neumann: self.neumann,
        }
    }
}

impl<S: Backend> Split<S> for Tv<S> {
    fn dual_len(&self) -> usize {
        2 * self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        for (c, along) in [Along::H, Along::W].into_iter().enumerate() {
            let d = self.difference(along, false);
            s.stencil(self.plane, self.n, d, (1.0, false), (x, 0), (u, c))?;
        }
        Ok(())
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        for (c, along) in [Along::H, Along::W].into_iter().enumerate() {
            let d = self.difference(along, true);
            s.stencil(self.plane, self.n, d, (1.0, c > 0), (u, c), (x, 0))?;
        }
        Ok(())
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        if self.isotropic {
            s.group(per(&self.lam), 2, Group::Clip, self.plane, (0, 0), u)
        } else {
            s.clip(per(&self.lam), self.plane, (0, 0), u)
        }
    }

    /// 4 per differenced axis.
    fn norm2(&self) -> f64 {
        8.0
    }
}

impl<S: Backend> Term<S> for Tv<S> {
    /// `D^H D` is one five-point stencil.
    fn add_normal(
        &mut self,
        s: &S,
        rho: &S::Scalars,
        v: &S::Vector,
        _: (&mut S::Vector, &mut S::Vector),
        out: &mut S::Vector,
    ) -> Result<()> {
        s.laplacian(self.plane, self.neumann, per(rho), v, out)
    }

    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        if self.isotropic {
            s.group(num(0.0), 2, Group::Norm, self.plane, (0, 0), u)?;
        }
        s.measure(Norm::One, self.plane, (0, 0), u, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}
