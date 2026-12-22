//! `homodyne`: the direct partial-Fourier reconstruction.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::params::Params;
use super::super::space::{num, status};
use super::partial_fourier::{AXIS, QUALITY, WORKFLOWS, finish, no_maps, phase, weighed};
use super::partial_output::COIL_IMAGES;
use super::{Lines, Set};
use crate::core::error::Result;
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "homodyne",
    doc: "Homodyne partial Fourier: x = Re(F^H(ramp y) conj(p)) p for every coil, the ramp counting each line once together with its mirror (the Nyquist line of an even axis, its own mirror, once) and p the low-resolution phase. On low-SNR data such as a single M4Raw repetition it can do worse than zero filling. So can it where the phase varies faster than the symmetric band resolves, since it drops the imaginary part.",
    citation: "Noll, Nishimura and Macovski, IEEE Trans Med Imaging 10:154 (1991)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "partial_fourier",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::CoilImages,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::PartialFourier,
    accel_limit: "sampled fraction above 1/2",
    workflows: WORKFLOWS,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[COIL_IMAGES],
    quality: QUALITY,
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: false,
    draws: false,
    params: &[AXIS],
    refuse: no_maps,
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let mut tmp = s.vector(i.coils.data())?;
    let phasor = phase(s, &i, p, &mut tmp)?;
    let full = weighed(
        s,
        &i.coils,
        (i.y.kspace()?, &i.mask),
        p,
        Lines::Ramp,
        &mut tmp,
    )?;
    s.copy(&full, x)?;
    s.project(Set::Phase, Some(&phasor), x)?;
    rec.put(s, Stat::Status, num(status::CONVERGED))?;
    rec.put(s, Stat::Iterations, num(0.0))?;
    finish(s, p, &phasor, x)
}
