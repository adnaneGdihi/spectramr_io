//! `conjugate_phase`: `gridding` on [`SenseB0`], `x = A^H (W y) / sum w`: each sample is turned
//! back by the phase its field value gave it. No inverse, so the blur left grows with the field's
//! gradient; `cg_sense_b0` solves the system.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::cg_sense_b0::{FIELD, SEGMENTS, TIMES, field_of, refuse_field};
use super::gridding::{DENSITY, refuse_density, weighted_adjoint, weights};
use super::sense_b0::SenseB0;
use super::{NUFFT, Ops, TRAJECTORY, off_grid, refuse_trajectory};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "conjugate_phase",
    doc: "Conjugate-phase reconstruction: the weighted adjoint of the off-resonance system, \
          x = A^H (w y) / sum w, time-segmented.",
    citation: "Noll, Meyer, Pauly, Nishimura and Macovski, IEEE Trans Med Imaging 10:629 (1991)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "sense_nufft_b0",
    tier: 2,
    accel_limit: "none; undersampling shows as streaks or spiral swirl",
    workflows: &[
        Workflow::Functional,
        Workflow::Structural,
        Workflow::Dynamic,
    ],
    map_sets: Axis::Independent,
    optional: &[Input::Weights],
    arrays: &[TRAJECTORY, FIELD, TIMES],
    linear: true,
    convergence: Convergence::Direct,
    params: &[SEGMENTS, DENSITY],
    refuse: |s, p| {
        refuse_trajectory("conjugate_phase", s)?;
        refuse_field(&META, s)?;
        refuse_density("conjugate_phase", s, p)
    },
    ..NUFFT
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let field = field_of(META.name, &i.arrays, p)?;
    let (w, inverse) = weights(s, &i.coils, i.mask, &off, p)?;
    let mut a = SenseB0::new(s, i.coils, i.maps, &off, &field, w, false)?;
    weighted_adjoint(s, &mut a, i.y.kspace()?, &inverse, &mut out[0], rec)
}
