//! Second-order total generalised variation (Bredies, Kunisch and Pock 2010; Knoll et al. 2011):
//! `min_v alpha1 ||D x - v||_{2,1} + alpha0 ||E v||_{2,1}` over the stacked primal `(x, v)`, `D`
//! the periodic forward differences and `E` the symmetrised backward ones,
//! `E v = (Db_h v_h, Db_w v_w, (Db_w v_h + Db_h v_w) / sqrt 2)`, `Db = -D^H`. The `1 / sqrt 2`
//! makes the Euclidean norm of the three the Frobenius norm of the symmetric tensor.

use super::super::ops::Operator;
use super::super::reg::{Pair, Split};
use super::super::space::{Norm, Op, Space, num, per};
use super::terms::Term;
use super::{Along, Group, Stencil};
use crate::core::error::Result;
use crate::solvers::Backend;

pub const PAIR: Pair = Pair {
    g: "tgv2",
    transform: "finite_differences",
    exact_prox: false,
    quadratic: false,
};

const ROOT: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The periodic `D`, or `D^H` with `adjoint`.
const fn stencil(along: Along, adjoint: bool) -> Stencil {
    Stencil {
        along,
        adjoint,
        neumann: false,
    }
}
const COPY: Stencil = stencil(Along::Block, false);

/// `alpha1 ||D x - v||` on `(x, v_h, v_w)`.
pub struct First<S: Space> {
    pub lam: S::Scalars,
    pub plane: (usize, usize),
    pub n: usize,
}

impl<S: Backend> Split<S> for First<S> {
    fn dual_len(&self) -> usize {
        2 * self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        for (c, along) in [Along::H, Along::W].into_iter().enumerate() {
            let (p, n) = (self.plane, self.n);
            s.stencil(p, n, stencil(along, false), (1.0, false), (x, 0), (u, c))?;
            s.stencil(p, n, COPY, (-1.0, true), (x, c + 1), (u, c))?;
        }
        Ok(())
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let (p, n) = (self.plane, self.n);
        for (c, along) in [Along::H, Along::W].into_iter().enumerate() {
            s.stencil(p, n, stencil(along, true), (1.0, c > 0), (u, c), (x, 0))?;
            s.stencil(p, n, COPY, (-1.0, false), (u, c), (x, c + 1))?;
        }
        Ok(())
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.group(per(&self.lam), 2, Group::Clip, self.plane, (0, 0), u)
    }

    /// `||D||^2 + 1`.
    fn norm2(&self) -> f64 {
        9.0
    }
}

/// `alpha0 ||E v||` on `(x, v_h, v_w)`.
pub struct Second<S: Space> {
    pub lam: S::Scalars,
    pub plane: (usize, usize),
    pub n: usize,
}

/// `(component of E v, component of v, axis, weight)`: `E v` as a sum of `weight Db_axis v_c`.
const TERMS: [(usize, usize, Along, f64); 4] = [
    (0, 0, Along::H, 1.0),
    (1, 1, Along::W, 1.0),
    (2, 0, Along::W, ROOT),
    (2, 1, Along::H, ROOT),
];

impl<S: Backend> Split<S> for Second<S> {
    fn dual_len(&self) -> usize {
        3 * self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        for (k, &(out, v, along, w)) in TERMS.iter().enumerate() {
            let add = TERMS[..k].iter().any(|t| t.0 == out);
            let back = stencil(along, true);
            s.stencil(self.plane, self.n, back, (-w, add), (x, v + 1), (u, out))?;
        }
        Ok(())
    }

    /// `Db^H = -D`; `x`'s own block is 0.
    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.zero(x)?;
        for &(out, v, along, w) in &TERMS {
            let d = stencil(along, false);
            s.stencil(self.plane, self.n, d, (-w, true), (u, out), (x, v + 1))?;
        }
        Ok(())
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.group(per(&self.lam), 3, Group::Clip, self.plane, (0, 0), u)
    }

    fn norm2(&self) -> f64 {
        8.0
    }
}

macro_rules! term {
    ($t:ident, $comps:literal) => {
        impl<S: Backend> Term<S> for $t<S> {
            fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
                s.group(num(0.0), $comps, Group::Norm, self.plane, (0, 0), u)?;
                s.measure(Norm::One, self.plane, (0, 0), u, out)?;
                s.map(Op::Mul, per(out), per(&self.lam), out)
            }
        }
    };
}
term!(First, 2);
term!(Second, 3);

/// `A` on the first block of `(x, v_h, v_w)`.
pub struct Padded<S: Space, A> {
    pub a: A,
    plane: (usize, usize),
    n: usize,
    image: S::Vector,
    normal: S::Vector,
}

impl<S: Backend, A: Operator<S>> Padded<S, A> {
    pub fn new(s: &S, a: A, plane: (usize, usize), n: usize) -> Result<Self> {
        Ok(Padded {
            a,
            plane,
            n,
            image: s.vector(n)?,
            normal: s.vector(n)?,
        })
    }

    fn head(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        s.stencil(
            self.plane,
            self.n,
            COPY,
            (1.0, false),
            (x, 0),
            (&mut self.image, 0),
        )
    }

    /// `(v, 0, 0)` into `x`.
    fn pad(&self, s: &S, v: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.zero(x)?;
        s.stencil(self.plane, self.n, COPY, (1.0, false), (v, 0), (x, 0))
    }
}

impl<S: Backend, A: Operator<S>> Operator<S> for Padded<S, A> {
    fn image_len(&self) -> usize {
        3 * self.n
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.head(s, x)?;
        self.a.forward(s, &self.image, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, &mut self.image)?;
        self.pad(s, &self.image, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.head(s, x)?;
        self.a.normal(s, &self.image, &mut self.normal)?;
        self.pad(s, &self.normal, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        if let Some(x) = x {
            self.head(s, x)?;
        }
        self.a.misfit(s, x.map(|_| &self.image), y, out)
    }

    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        self.a.bound(s, out)
    }
}
