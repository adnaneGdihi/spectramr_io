//! Regularisers `R`, written against [`Space`]. Each holds its weight as one scalar per item, so a
//! weight scaled by the item's own data stays the item's own.
//!
//! A lane adds a regulariser as one file here plus its `mod` line. It implements [`Prox`] when its
//! proximal map is closed-form (FISTA, POGM, ADMM), [`Split`] when it is `g(K x)` with a simple
//! dual prox (PDHG, ADMM), or both. A regulariser that couples the `frames` of an item (low rank
//! over time, temporal differences) is given the [`super::space::Grid`] when it is built and
//! treats the vector as `(frames, h, w)`; the traits do not change.

use super::space::Space;
use crate::core::error::Result;

pub mod elastic;
pub mod l1;
pub mod l2;
pub mod shifts;
pub mod wavelet;

/// A regulariser `weight g(G x)` as a method declares it. `g` alone always has a closed-form prox;
/// what differs is whether the composition does. Each file here holds the pair it implements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub g: &'static str,
    pub transform: &'static str,
    /// The prox of `g(G x)` is closed-form: `G` is the identity or `G G^H = I`. Implements [`Prox`].
    pub exact_prox: bool,
    /// `g(G x)` is quadratic, so its gradient joins the normal equations.
    pub quadratic: bool,
}

/// `R` with a proximal map.
pub trait Prox<S: Space> {
    /// Whether every prox is that of another function, as with random shifts: the iterate then
    /// settles nowhere, so a solve makes no claim of convergence.
    fn moving(&self) -> bool {
        false
    }
    /// `out = R(x)`, the weight included. `x` is not changed.
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()>;
    /// `x = argmin_u 1/2 ||u - x||^2 + step R(u)`, `step` per item.
    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()>;
}

/// `R(x) = g(K x)`.
pub trait Split<S: Space> {
    /// Elements of one item's `K x`.
    fn dual_len(&self) -> usize;
    /// `u = K x`.
    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()>;
    /// `x = K^H u`.
    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()>;
    /// `u = prox_{sigma g*}(u)`. For a norm this is the projection on its dual ball and `sigma`
    /// is unread.
    fn dual_prox(&mut self, s: &S, sigma: &S::Scalars, u: &mut S::Vector) -> Result<()>;
    /// An upper bound on `||K||^2`.
    fn norm2(&self) -> f64;
}
