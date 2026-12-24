//! `zero_filled`: `x = A^H y`, the baseline every other method is scored against.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::ops::{Operator, sense::Sense};
use super::super::params::Params;
use super::super::space::Space;
use super::{Inputs, Record};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "zero_filled",
    doc: "The adjoint reconstruction A^H y: unmeasured samples are zero, coils are combined by \
          their conjugate maps. No density compensation.",
    citation: "Pruessmann et al., Magn Reson Med 42:952 (1999)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "sense_cartesian",
    regularisers: &[],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

pub fn run<S: Space>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    a.rhs(s, i.y.kspace()?, x)?;
    rec.done(s)?;
    rec.objective(s, &mut a, (x, i.y), None)
}
