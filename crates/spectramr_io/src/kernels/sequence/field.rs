//! The field magnitude under a gradient. A gradient of the component along B0 comes with
//! transverse components (Maxwell: zero divergence and curl); spins precess at `|B|`.

use crate::core::error::{Error, Result};
use crate::pulseq::GAMMA_HZ_PER_T;

/// The scanner axis B0 points along: `z` in a solenoid, across the bore in a Halbach array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B0Axis {
    X,
    Y,
    Z,
}

impl B0Axis {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "x" => Ok(B0Axis::X),
            "y" => Ok(B0Axis::Y),
            "z" => Ok(B0Axis::Z),
            other => Err(Error::Value(format!(
                "b0_axis must be 'x', 'y' or 'z', got {other:?}"
            ))),
        }
    }
}

/// `gamma (|B| - B0 - G.r)` in Hz at `r` (m) for the gradient `g` (Hz/m), without expansion in
/// `1 / B0`. The coil whose gradient runs along B0 is taken as symmetric about it (`alpha = 1/2`).
pub fn concomitant_hz(g: [f64; 3], r: [f64; 3], field_t: f64, axis: B0Axis) -> f64 {
    let a = axis as usize;
    let along = GAMMA_HZ_PER_T * field_t + g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
    let across: f64 = (0..3)
        .filter(|&p| p != a)
        .map(|p| (g[p] * r[a] - 0.5 * g[a] * r[p]).powi(2))
        .sum();
    if along > 0.0 {
        // The difference of nearly equal numbers, rationalised.
        across / ((along * along + across).sqrt() + along)
    } else {
        (along * along + across).sqrt() - along
    }
}
