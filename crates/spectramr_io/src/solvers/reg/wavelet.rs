//! `R(x) = lam ||D Psi x||_1`: `Psi` the orthonormal periodised wavelet of every plane, `D` the
//! detail coefficients (the coarse band is not penalised unless asked). `Psi` is orthonormal, so
//! `Psi^H S_t(Psi x)` is the exact prox.

use super::super::space::{Corner, Norm, Op, Space, per};
use super::{Pair, Prox, Split};
use crate::core::error::Result;
use crate::kernels::wavelet::Bank;

pub const PAIR: Pair = Pair {
    g: "l1_of_details",
    transform: "orthonormal_wavelet",
    exact_prox: true,
    quadratic: false,
};

/// An orthonormal wavelet on image vectors, and which of its coefficients a penalty leaves alone.
pub struct Details<S: Space> {
    bank: Bank,
    taps: S::Weights,
    pub plane: (usize, usize),
    /// The coarse band, empty where it is penalised too.
    pub free: Corner,
    tmp: S::Vector,
}

impl<S: Space> Details<S> {
    /// On vectors of `n` elements in `(h, w)` planes; `coarse` penalises the coarse band too.
    pub fn new(s: &S, bank: Bank, plane: (usize, usize), n: usize, coarse: bool) -> Result<Self> {
        let corner = bank.coarse(plane.0, plane.1)?;
        Ok(Details {
            taps: s.weights(&bank.taps())?,
            tmp: s.vector(n)?,
            free: if coarse { (0, 0) } else { corner },
            bank,
            plane,
        })
    }

    /// `x = Psi x`, or `Psi^H x`.
    pub fn apply(&mut self, s: &S, inverse: bool, x: &mut S::Vector) -> Result<()> {
        let (b, t) = (&self.bank, &self.taps);
        s.wavelet(b, t, self.plane, inverse, x, &mut self.tmp)
    }
}

pub struct L1Wavelet<S: Space> {
    lam: S::Scalars,
    t: S::Scalars,
    details: Details<S>,
    n: usize,
    coef: S::Vector,
}

impl<S: Space> L1Wavelet<S> {
    /// As [`Details::new`].
    pub fn new(
        s: &S,
        lam: S::Scalars,
        bank: Bank,
        plane: (usize, usize),
        n: usize,
        coarse: bool,
    ) -> Result<Self> {
        Ok(L1Wavelet {
            t: s.scalars(0.0)?,
            coef: s.vector(n)?,
            details: Details::new(s, bank, plane, n, coarse)?,
            lam,
            n,
        })
    }
}

impl<S: Space> Prox<S> for L1Wavelet<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.copy(x, &mut self.coef)?;
        self.details.apply(s, false, &mut self.coef)?;
        s.measure(
            Norm::One,
            self.details.plane,
            self.details.free,
            &self.coef,
            out,
        )?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        self.details.apply(s, false, x)?;
        s.soft(per(&self.t), self.details.plane, self.details.free, x)?;
        self.details.apply(s, true, x)
    }
}

impl<S: Space> Split<S> for L1Wavelet<S> {
    fn dual_len(&self) -> usize {
        self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        s.copy(x, u)?;
        self.details.apply(s, false, u)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(u, x)?;
        self.details.apply(s, true, x)
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(per(&self.lam), self.details.plane, self.details.free, u)
    }

    fn norm2(&self) -> f64 {
        1.0
    }
}
