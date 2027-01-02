//! The metal, chemical-shift, flow and gradient-hardware axes on a volume
//! (`catalogue/metal_chemistry.py`, `chemical_shift_phase.py`, `flow.py`, `hardware_field.py`,
//! `recon_gradwarp.py`, `sequence_offres.py`), both modes of each owner:
//!
//! - [`metal`]: `metal_artifact`, a 3-D dipole that moves signal along readout and, in a
//!   multislice stack, across slices;
//! - [`gains`]: `chemical_shift_phase` and `flow_voids`, one real gain per voxel;
//! - [`lines`]: `flow_ghosts`, `b0_drift` and `gradient_delay`, factors on the `(slice or kz, ky)`
//!   lines in the geometry's acquisition order;
//! - [`warp`]: `gradwarp_residual`, a 3-D pull-back;
//! - [`offres`]: `offres_blur_noncartesian` in 3-D; a multislice stack is the per-slice fold.
//!
//! The options, checks, draws and value arithmetic are the 2-D kernels'. An axis whose owner returns
//! `x` itself at θ = 0, or multiplies and splats in `x`'s dtype, keeps a real input's sign
//! ([`ChemPlan::keeps_sign`]); the others return `|y|` for a real input.

pub(crate) mod gains;
pub(crate) mod lines;
pub(crate) mod metal;
pub(crate) mod offres;
#[cfg(test)]
mod tests;
pub(crate) mod warp;

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::super::kernels::math::elementwise::scale_by;
use super::super::C32;
use super::super::drift::B0Drift;
use super::super::fat_water::ChemicalShiftPhase;
use super::super::flow::{FlowGhosts, FlowVoids};
use super::super::gradwarp::{GradwarpResidual, ResidualSetup};
use super::super::metal::{MetalArtifact, Parts};
use super::super::offres::OffresBlur;
use super::super::op::OpSpec;
use super::super::phase::GradientDelay;
use super::plan::VolPlan;
use super::{BOTH, NO_DETAIL, VOL_ONLY, Vol, VolOp, boxed};

/// One axis's plan.
pub(crate) enum ChemPlan {
    /// θ = 0 of an axis whose owner returns `x` itself.
    Input,
    Metal(metal::MetalPlan),
    Fat(gains::FatPlan),
    Voids(gains::VoidPlan),
    Ghosts(lines::GhostPlan),
    Drift(lines::DriftPlan),
    /// `gradient_delay`: the ramp constant.
    Delay(f32),
    Residual(ResidualSetup),
    Offres(Box<offres::OffresPlan>),
}

impl ChemPlan {
    /// Whether a real input stays real with its sign, instead of `|y|`.
    pub(crate) fn keeps_sign(&self) -> bool {
        matches!(
            self,
            ChemPlan::Input | ChemPlan::Metal(_) | ChemPlan::Fat(_) | ChemPlan::Voids(_)
        )
    }
}

pub(super) fn ops() -> [VolOp; 8] {
    const OFFRES: &[&str] = &["b0_map_hz", "trajectory", "readout_times_s"];
    [
        op!(MetalArtifact, BOTH, &["rand", "z0"], &[], NO_DETAIL),
        op!(ChemicalShiftPhase, BOTH, &["rand"], &["fat_map"], NO_DETAIL),
        op!(FlowGhosts, BOTH, &["rand"], &["vessel_map"], NO_DETAIL),
        op!(FlowVoids, BOTH, &["rand"], &["vessel_map"], NO_DETAIL),
        op!(B0Drift, BOTH, &[], &[], NO_DETAIL),
        op!(GradientDelay, BOTH, &[], &[], NO_DETAIL),
        op!(GradwarpResidual, BOTH, &["randn"], &[], NO_DETAIL),
        op!(OffresBlur, VOL_ONLY, &["rand"], OFFRES, NO_DETAIL),
    ]
}

fn wrap(p: ChemPlan) -> Result<Option<VolPlan>> {
    Ok(Some(VolPlan::Chemistry(p)))
}

/// A plan that keeps the input's dtype ([`ChemPlan::keeps_sign`]), on either dtype.
pub(super) fn run_image<E: Parts>(p: &ChemPlan, v: &Vol, x: &[E], out: &mut [E]) -> Result<()> {
    match p {
        ChemPlan::Input => {
            out.copy_from_slice(x);
            Ok(())
        }
        ChemPlan::Metal(p) => metal::run(p, v, x, out),
        ChemPlan::Fat(p) => gains::fat(p, v, x, out),
        ChemPlan::Voids(p) => gains::voids(p, v, x, out),
        _ => Err(Error::Value("this volume axis runs on complex data".into())),
    }
}

pub(super) fn run_host(p: &ChemPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    match p {
        ChemPlan::Ghosts(p) => lines::ghosts(p, v, x, out),
        ChemPlan::Drift(p) => lines::drift(p, v, x, out),
        &ChemPlan::Delay(c) => lines::delay(c, v, x, out),
        ChemPlan::Residual(p) => warp::run(p, v, x, out),
        ChemPlan::Offres(p) => offres::run(p, v, x, out),
        _ => run_image(p, v, x, out),
    }
}

/// `out = x gain`, row by row: `gain([b, c, k, j], row)` fills the `W` gains of one readout row.
fn scale_rows<E: Parts>(
    v: &Vol,
    x: &[E],
    out: &mut [E],
    gain: impl Fn([usize; 4], &mut [f32]) + Sync,
) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    let threads = threads_for(size_of_val(out), v.threads);
    try_for_each_run(out, w, threads, |first, run| {
        let mut g = vec![0f32; w];
        for (r, row) in (first..).zip(run.chunks_exact_mut(w)) {
            gain([r / (c * d * h), r / (d * h) % c, r / h % d, r % h], &mut g);
            row.copy_from_slice(&x[r * w..][..w]);
            scale_by(row, &g);
        }
        Ok(())
    })
}
