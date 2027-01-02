//! The field and geometry axes' volume realisations (`degradations/volume/fields_b0.py`,
//! `fields_maps.py`, `geometric.py`, `magic_angle.py`), one 3-D field per subject that both modes
//! sample: a multislice stack sees the field a volume does.
//!
//! - phase ([`phase`], [`dipole`]): `b0` (D10), `susceptibility` (D17), `concomitant_phase` (D23);
//! - gain ([`gain`]): `bias` (D11), `coil_miscal` (D18);
//! - collagen patches ([`collagen`]): `magic_angle` (D22);
//! - displacement ([`displace`]): `b0_geometric_distortion` (D10b), `geometric_warp` (D20),
//!   `gradient_nonlinearity` (D21).
//!
//! Fields are built on the owner's coordinates (`grid::field_axes_3d`: mm over the largest
//! half-extent, or each axis over its own FOV). A factor is made once per subject and multiplied
//! into every coil. Equivalence given the owner's draws: the polynomials, the noise upsampling
//! and the grids bitwise; the cosine modes by angle addition in float64 against the owner's `cos`
//! of a float32 sum; `sin`, `cos`, `exp` through the twins the device runs, so host and CUDA agree
//! bitwise except for `susceptibility`'s FFT. A phase factor is multiplied in once with its
//! dropout, so a non-finite voxel stays non-finite but not always with the owner's NaN pattern.
//! Peak memory beyond the output: a factor per `(subject, voxel)`, or three float32 per voxel of
//! one subject for a warp.

pub(crate) mod collagen;
pub(crate) mod dipole;
pub(crate) mod displace;
pub(crate) mod gain;
pub(crate) mod grids;
pub(crate) mod phase;
#[cfg(test)]
mod tests;

use super::super::super::core::error::Result;
use super::super::super::kernels::math::cscale::complex_planes_threads;
use super::super::super::kernels::math::elementwise::mul_field_threads;
use super::super::C32;
use super::super::field_maps::B0;
use super::super::fields::CoilMiscal;
use super::super::geometric::B0Geometric;
use super::super::geowarp::{GeometricWarp, GradientNonlinearity};
use super::super::level::Bias;
use super::super::magic::MagicAngle;
use super::plan::VolPlan;
use super::{BOTH, NO_DETAIL, OpSpec, Vol, VolOp, boxed};

const TWO_PI: f32 = std::f64::consts::TAU as f32;
/// The floor of a peak the owner clamps at `finfo(float32).tiny`.
pub(crate) const TINY: f32 = f32::MIN_POSITIVE;

/// One field axis's plan: its draws, tables and scalars, never a `D H W` table.
pub(crate) enum FieldPlan {
    B0(phase::B0Plan),
    Dipole(dipole::DipolePlan),
    Concomitant(phase::ConcomitantPlan),
    Bias(gain::BiasPlan),
    Miscal(gain::MiscalPlan),
    Collagen(collagen::CollagenPlan),
    Displace(displace::DisplacePlan),
}

pub(super) fn ops() -> [VolOp; 9] {
    [
        op!(B0, BOTH, &["randn"], &[], NO_DETAIL),
        op!(B0Geometric, BOTH, &["randn"], &[], NO_DETAIL),
        op!(Bias, BOTH, &["rand"], &[], NO_DETAIL),
        op!(dipole::Susceptibility, BOTH, &["randn"], &[], NO_DETAIL),
        op!(CoilMiscal, BOTH, &["rand"], &[], NO_DETAIL),
        op!(GeometricWarp, BOTH, &["rand"], &[], NO_DETAIL),
        op!(GradientNonlinearity, BOTH, &["randn"], &[], NO_DETAIL),
        op!(
            MagicAngle,
            BOTH,
            &["randn", "rand"],
            &["foreground_mask"],
            NO_DETAIL
        ),
        op!(phase::Concomitant, BOTH, &[], &[], NO_DETAIL),
    ]
}

fn wrap(p: FieldPlan) -> Result<Option<VolPlan>> {
    Ok(Some(VolPlan::Field(p)))
}

pub(super) fn run_host(p: &FieldPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [_, _, d, h, w] = v.shape;
    let (vol, t) = (d * h * w, v.threads);
    match p {
        FieldPlan::B0(p) => complex_planes_threads(x, &p.factor(v)?, vol, out, t),
        FieldPlan::Dipole(p) => complex_planes_threads(x, &p.factor(v)?, vol, out, t),
        FieldPlan::Concomitant(p) => complex_planes_threads(x, &p.factor(v)?, h * w, out, t),
        FieldPlan::Bias(p) => mul_field_threads(Some(x), &p.factor(v)?, vol, out, t),
        FieldPlan::Miscal(p) => mul_field_threads(Some(x), &p.factor(v)?, vol, out, t),
        FieldPlan::Collagen(p) => mul_field_threads(Some(x), &p.factor(v, x)?, vol, out, t),
        FieldPlan::Displace(p) => p.run_host(v, x, out),
    }
}
