//! Lane: non-Cartesian and multislice operators (SENSE over the NUFFT, its Toeplitz normal
//! operator, the time-segmented off-resonance operator) and the methods on them.
//!
//! An operator without a closed bound returns `false` from `Operator::bound`, and the runner takes
//! the power iteration with its margin. Data off the grid is `(items, frames, coils, M)`, `M` from
//! the array `trajectory`, and the mask slot holds the square root of the weights.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/noncart.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::check::Shape;
use super::meta::ArraySpec;
use super::methods::{Array, Named};
use crate::core::error::{Error, Result};
use sense_nufft::Off;

mod cg_sense_b0;
mod cg_sense_nufft;
mod gridding;
mod l1_image_nufft;
mod l1_wavelet_nufft;
pub mod segments;
pub mod sense_b0;
pub mod sense_nufft;
pub mod transform;

pub use transform::{Ops, Spec};

super::methods::methods! { cg_sense_nufft, cg_sense_b0, gridding, l1_wavelet_nufft, l1_image_nufft }

pub(crate) const TRAJECTORY: ArraySpec = ArraySpec {
    name: "trajectory",
    real: true,
    rank: 4,
    unit: "rad/voxel",
    required: true,
    doc: "(..., 2, M), the leading dims 1 or k-space's, row 0 along the image's first axis, in \
          [-pi, pi].",
};

/// The trajectory's shape against the call's.
pub(crate) fn refuse_trajectory(name: &str, s: &Shape) -> Result<()> {
    let g = s.coils.grid;
    match s.array("trajectory") {
        Some([i, f, 2, _]) if [1, g.items].contains(i) && [1, g.frames].contains(f) => Ok(()),
        got => Err(Error::Value(format!(
            "{name}: trajectory must be (items, frames, 2, M) with items 1 or {} and frames 1 or \
             {}, got {got:?}",
            g.items, g.frames
        ))),
    }
}

/// The trajectory among a call's arrays.
pub(crate) fn off_grid<'a, S: Ops>(name: &str, arrays: &'a [Named<S>]) -> Result<Off<'a, S>> {
    (arrays.iter())
        .find_map(|a| match &a.data {
            Array::Real(v) if a.name == "trajectory" => Some(Off {
                traj: v,
                traj_dims: &a.dims,
            }),
            _ => None,
        })
        .ok_or_else(|| Error::Value(format!("{name}: requires the array trajectory")))
}

#[cfg(test)]
mod tests;
