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

pub struct L1Wavelet<S: Space> {
    lam: S::Scalars,
    t: S::Scalars,
    bank: Bank,
    taps: S::Weights,
    plane: (usize, usize),
    free: Corner,
    n: usize,
    coef: S::Vector,
    tmp: S::Vector,
}

impl<S: Space> L1Wavelet<S> {
    /// On image vectors of `n` elements in `(h, w)` planes; `coarse` penalises the coarse band too.
    pub fn new(
        s: &S,
        lam: S::Scalars,
        bank: Bank,
        plane: (usize, usize),
        n: usize,
        coarse: bool,
    ) -> Result<Self> {
        let corner = bank.coarse(plane.0, plane.1)?;
        Ok(L1Wavelet {
            t: s.scalars(0.0)?,
            taps: s.weights(&bank.taps())?,
            coef: s.vector(n)?,
            tmp: s.vector(n)?,
            free: if coarse { (0, 0) } else { corner },
            lam,
            bank,
            plane,
            n,
        })
    }
}

impl<S: Space> Prox<S> for L1Wavelet<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.copy(x, &mut self.coef)?;
        let (b, t) = (&self.bank, &self.taps);
        s.wavelet(b, t, self.plane, false, &mut self.coef, &mut self.tmp)?;
        s.measure(Norm::One, self.plane, self.free, &self.coef, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        let (b, t) = (&self.bank, &self.taps);
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        s.wavelet(b, t, self.plane, false, x, &mut self.tmp)?;
        s.soft(per(&self.t), self.plane, self.free, x)?;
        s.wavelet(b, t, self.plane, true, x, &mut self.tmp)
    }
}

impl<S: Space> Split<S> for L1Wavelet<S> {
    fn dual_len(&self) -> usize {
        self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        s.copy(x, u)?;
        s.wavelet(&self.bank, &self.taps, self.plane, false, u, &mut self.tmp)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(u, x)?;
        s.wavelet(&self.bank, &self.taps, self.plane, true, x, &mut self.tmp)
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(per(&self.lam), self.plane, self.free, u)
    }

    fn norm2(&self) -> f64 {
        1.0
    }
}
