//! The backend operations of the virtual conjugate coils ([`super::vcc`]), beside those of
//! `calib`.

use crate::core::error::Result;
use crate::solvers::space::Space;

pub trait Ops: Space {
    /// `out (items, 2 coils, h, w)`: the coil planes of `x (items, coils, h, w)`, then their
    /// conjugates; with `mirror` the conjugate is read at `-k`, index `(2 (n / 2) - i) mod n` of
    /// each axis of length `n`, where `n / 2` holds `k = 0`.
    fn conjugate_coils(
        &self,
        coils: usize,
        plane: (usize, usize),
        mirror: bool,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = x / |x|`, and 1 where `|x|` is at most [`PHASE_FLOOR`] of the largest of its plane of
    /// `plane` elements: a vanishing pixel's phase is round-off, which differs between backends.
    fn unit(&self, plane: usize, x: &Self::Vector, out: &mut Self::Vector) -> Result<()>;
    /// `out = i Im x`.
    fn imaginary(&self, x: &Self::Vector, out: &mut Self::Vector) -> Result<()>;
}

/// The magnitude, over the plane's largest, under which a pixel has no phase.
pub const PHASE_FLOOR: f32 = 1.0 / 16384.0;

/// The index of `-k` along an axis of length `n` under the centred DFT.
pub fn mirrored(i: usize, n: usize) -> usize {
    (2 * (n / 2) + n - i) % n
}
