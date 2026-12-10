//! The Rician magnitude, the one kernel of the registry axis `rician` and the core op
//! `rician_noise` (`degrade::noise`) and the stage `RandomRicianNoise`
//! (`transforms::project::intensity_aug`).
//!
//! `sqrt((x + a s)^2 + (b s)^2)` on the signed `x`, each product rounded before its add (Rust
//! never contracts to a fused multiply-add) and IEEE's square root: bitwise the owners' float32
//! order. The core op calls it on `|x|` and multiplies by `sign(x)`.

use super::Real;

/// `x` under the complex noise `(a s, b s)`, as a magnitude.
#[inline(always)]
pub fn rician_magnitude<T: Real>(x: T, a: T, b: T, s: T) -> T {
    let (u, v) = (x + a * s, b * s);
    (u * u + v * v).sqrt()
}
