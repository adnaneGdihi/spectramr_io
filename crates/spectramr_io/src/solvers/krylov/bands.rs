//! The lane's operations on groups of elements: the derivatives of a smoothed isotropic norm, and
//! the per-band statistics and thresholds of VDAMP.

use super::Ops;
use crate::core::error::Result;

/// What [`Bands::curve`] writes, from `|u|^2` over the two components of an element and
/// `w = 1 / sqrt(|u|^2 + eps)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Curve {
    /// `w v`: the gradient of the norm at `v = u`.
    Weight = 0,
    /// `w v - w^3 Re <u, v> u`: its second derivative at `u`, applied to `v`.
    Hessian = 1,
    /// `w` in the first component, 0 in the second.
    Peak = 2,
    /// `(|u|^2 + eps)^(1/4)` in the first component, 0 in the second: its squared norm is the
    /// smoothed norm.
    Root = 3,
}

/// One band of a wavelet decomposition: a rectangle of the plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Band {
    pub at: (usize, usize),
    pub size: (usize, usize),
}

impl Band {
    /// The coarse band, then the three of every level from the coarsest.
    pub fn all((h, w): (usize, usize), levels: usize) -> Vec<Band> {
        let (mut a, mut b) = (h >> levels, w >> levels);
        let mut bands = vec![Band {
            at: (0, 0),
            size: (a, b),
        }];
        for _ in 0..levels {
            for at in [(0, b), (a, 0), (a, b)] {
                bands.push(Band { at, size: (a, b) });
            }
            (a, b) = (2 * a, 2 * b);
        }
        bands
    }

    pub fn count(&self) -> usize {
        self.size.0 * self.size.1
    }
}

/// The thresholds [`Bands::damp`] tries.
pub const GRID: usize = 64;

/// One band's step of VDAMP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damp {
    /// The row length of the plane.
    pub width: usize,
    /// The band and how many there are.
    pub index: (usize, usize),
    pub band: Band,
    /// `c` fits `c (g - alpha r)` to `r` instead of `1 / (1 - alpha)`.
    pub fitted: bool,
}

impl Damp {
    /// The threshold `j` of the grid relative to `sqrt(tau)`, `j` from 0: up to one above the
    /// largest of `len` values of complex noise, `sqrt(ln len)`.
    pub fn threshold(&self, j: usize) -> f64 {
        (j + 1) as f64 / GRID as f64 * self.top()
    }

    pub fn top(&self) -> f64 {
        (self.band.count() as f64).ln().sqrt() + 1.0
    }
}

/// What the second-order and message-passing methods need beyond [`Ops`].
pub trait Bands: Ops {
    /// [`Curve`] of `u` and `v`, each of two components one after the other per item.
    fn curve(
        &self,
        kind: Curve,
        eps: &Self::Scalars,
        u: &Self::Vector,
        v: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `tau_b = sum_k spectra_b(k) (a(k) |z(k)|^2 + c(k))` for every band; `a` and `c` hold a plane
    /// for each of `items` items, 1 or all.
    fn spread(
        &self,
        spectra: &Self::Weights,
        ac: (&Self::Weights, &Self::Weights, usize),
        z: &Self::Vector,
        tau: &mut Self::Small,
    ) -> Result<()>;
    /// On the band of `job`: the threshold of [`GRID`] with the least complex SURE for the noise
    /// variance `tau`, `g` = `r` soft-thresholded by it, `alpha` its mean derivative, and
    /// `next = c (g - alpha r)`: 0 where `g = 0`, `r` where `alpha = 1`. `work` holds `GRID` values.
    fn damp(
        &self,
        job: &Damp,
        r_tau: (&Self::Vector, &Self::Small),
        thresholds: &mut Self::Small,
        work: &mut Self::Small,
        g_next: (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()>;
}
