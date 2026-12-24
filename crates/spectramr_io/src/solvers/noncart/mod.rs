//! Lane: non-Cartesian and multislice operators (SENSE over the NUFFT, its Toeplitz normal
//! operator, the time-segmented off-resonance operator) and the methods on them.
//!
//! An operator without a closed bound returns `false` from `Operator::bound`, and the runner takes
//! the power iteration with its margin. Data off the grid is `(items, frames, coils, M)`, `M` from
//! the array `trajectory`, and the mask slot holds the square root of the weights.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/noncart.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::algo::fista::FISTA;
use super::check::Shape;
use super::meta::*;
use super::methods::{Array, Named};
use super::space::Space;
use crate::core::error::{Error, Result};
use sense_nufft::Off;

pub(super) mod cg_sense_b0;
mod cg_sense_nufft;
mod conjugate_phase;
mod gridding;
mod l1_image_nufft;
mod l1_wavelet_nufft;
pub mod pairs;
pub mod segments;
pub mod sense_b0;
pub mod sense_nufft;
pub mod transform;

pub use pairs::{Keys, MOST, Segmented};
pub use transform::{Ops, Spec};

super::methods::methods! {
    cg_sense_nufft, cg_sense_b0, gridding, conjugate_phase, l1_wavelet_nufft, l1_image_nufft
}

/// What the rows of the lane share.
pub(crate) const NUFFT: SolverMeta = SolverMeta {
    name: "",
    doc: "",
    citation: "",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_nufft",
    regularisers: &[],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::NonCartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Maps],
    optional: &[],
    arrays: &[TRAJECTORY],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: |_, _| Ok(()),
};

pub(crate) const TRAJECTORY: ArraySpec = ArraySpec::real(
    "trajectory",
    2,
    "(2, M) per item or once for all, row 0 along the image's first axis, in [-pi, pi].",
)
.in_unit("rad/voxel")
.per_item();

/// The trajectory's shape against the call's; the core has checked its items.
pub(crate) fn refuse_trajectory(name: &str, s: &Shape) -> Result<()> {
    match s.array("trajectory") {
        Some([_, 2, _]) => Ok(()),
        got => Err(Error::Value(format!(
            "{name}: trajectory must be (2, M) per item, got {got:?}"
        ))),
    }
}

/// The float32 array `what` of a call: its values, the items it is given for and its dims.
pub(crate) fn held<'a, S: Space>(
    name: &str,
    arrays: &'a [Named<S>],
    what: &str,
) -> Result<(&'a S::Weights, usize, &'a [usize])> {
    (arrays.iter())
        .find_map(|a| match &a.data {
            Array::Real(v) if a.name == what => Some((v, a.items, &a.dims[..])),
            _ => None,
        })
        .ok_or_else(|| Error::Value(format!("{name}: requires the array {what}")))
}

/// The trajectory among a call's arrays, `(2, M)` or one per frame, `(.., 2, M)`.
pub(crate) fn off_grid<'a, S: Ops>(name: &str, arrays: &'a [Named<S>]) -> Result<Off<'a, S>> {
    let (traj, items, dims) = held(name, arrays, "trajectory")?;
    Ok(Off {
        traj,
        items,
        frames: dims[..dims.len() - 2].iter().product(),
        m: dims[dims.len() - 1],
    })
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod tests_b0;
#[cfg(test)]
mod tests_certificate;
#[cfg(test)]
mod tests_pdhg;
