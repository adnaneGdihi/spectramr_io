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
use super::super::super::core::scoped_par;
use super::super::super::kernels::math::elementwise::{mul_field_threads, try_for_chunks};
use super::super::super::kernels::select::min_max_by_threads;
use super::super::C32;
use super::super::field_maps::B0;
use super::super::fields::CoilMiscal;
use super::super::geometric::B0Geometric;
use super::super::geowarp::{GeometricWarp, GradientNonlinearity};
use super::super::level::Bias;
use super::super::magic::MagicAngle;
use super::plan::VolPlan;
use super::{BOTH, NO_DETAIL, OpSpec, Vol, VolOp, boxed};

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
        FieldPlan::B0(p) => times(x, &p.factor(v)?, vol, out, t),
        FieldPlan::Dipole(p) => times(x, &p.factor(v)?, vol, out, t),
        FieldPlan::Concomitant(p) => times(x, &p.factor(v)?, h * w, out, t),
        FieldPlan::Bias(p) => mul_field_threads(Some(x), &p.factor(v)?, vol, out, t),
        FieldPlan::Miscal(p) => mul_field_threads(Some(x), &p.factor(v)?, vol, out, t),
        FieldPlan::Collagen(p) => mul_field_threads(Some(x), &p.factor(v, x)?, vol, out, t),
        FieldPlan::Displace(p) => p.run_host(v, x, out),
    }
}

/// `out = x f`, `f` holding planes of `n` factors, each shared by an equal run of `out`'s planes
/// (the complex [`mul_field_threads`]).
fn times(x: &[C32], f: &[C32], n: usize, out: &mut [C32], threads: usize) -> Result<()> {
    let per = out.len() / f.len();
    let t = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    try_for_chunks(out, t, |start, piece| {
        let mut at = 0;
        while at < piece.len() {
            let (plane, i) = ((start + at) / n, (start + at) % n);
            let run = (n - i).min(piece.len() - at);
            let src = &x[start + at..][..run];
            let fac = &f[plane / per * n + i..][..run];
            for ((o, z), m) in piece[at..][..run].iter_mut().zip(src).zip(fac) {
                *o = z * m;
            }
            at += run;
        }
        Ok(())
    })
}

/// torch's `amax` of a non-negative `key` over `x`, at least `floor`; a NaN is kept.
fn peak<T: Copy + Send + Sync>(
    x: &[T],
    threads: usize,
    floor: f32,
    key: impl Fn(T) -> f32 + Sync,
) -> f32 {
    let top = min_max_by_threads(x, threads, &key).map_or(0.0, |(_, v)| key(v));
    if top.is_nan() || top >= floor {
        top
    } else {
        floor
    }
}
