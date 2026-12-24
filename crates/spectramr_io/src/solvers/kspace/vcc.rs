//! `vcc`: virtual conjugate coils. `conj(y_c(-k))` is the k-space of a coil of sensitivity
//! `conj(S_c) e^{-2 i phi}`, `phi` the image phase, so the coil count doubles for any method that
//! follows. The sampling of a virtual coil is the mirrored mask, and every solver here shares one
//! mask between the coils, so the mask must be its own mirror.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::Params;
use super::super::space::Coils;
use super::augment::{Ops, mirrored};
use crate::core::error::{Error, Result};
use crate::solvers::methods::{Inputs, Record};

/// Coil k-space and then its virtual coils.
pub const AUGMENTED: OutputSpec = OutputSpec {
    name: "kspace",
    real: false,
    unit: "as_input",
    dims: &[Dim::VirtualCoils, Dim::Plane],
};

pub static META: SolverMeta = SolverMeta {
    name: "vcc",
    doc: "Virtual conjugate coils of k-space: the coils followed by conj(y_c(-k)), for a method \
          without maps such as grappa. The mask must be its own mirror about the k-space centre. \
          It assumes a smooth image phase, which is not measured here: see vcc_maps.",
    citation: "Blaimer et al., Magn Reson Med 61:93 (2009)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "virtual_conjugate_coils",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none; the mask must satisfy M(k) = M(-k)",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[AUGMENTED],
    quality: &[],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

/// Refuses a mask that is not its own mirror: a virtual coil would claim samples it has not got.
pub(super) fn symmetric(name: &str, masks: &[f32], (h, w): (usize, usize)) -> Result<()> {
    for (m, mask) in masks.chunks(h * w).enumerate() {
        let lone = (0..h * w)
            .filter(|&p| mask[p] != mask[mirrored(p / w, h) * w + mirrored(p % w, w)])
            .count();
        if lone > 0 {
            return Err(Error::Value(format!(
                "{name}: the virtual coils are sampled at the mirrored mask, and every coil shares \
                 one mask: {lone} points of mask {m} and their mirrors about the k-space centre \
                 ({}, {}) differ",
                h / 2,
                w / 2
            )));
        }
    }
    Ok(())
}

/// The k-space where it was measured, followed by its virtual coils, into `out`; returns the
/// former, a coil buffer the caller may reuse.
pub(super) fn augment<S: Ops>(
    name: &str,
    s: &S,
    i: &Inputs<S>,
    out: &mut S::Vector,
) -> Result<S::Vector> {
    let c: Coils = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let masks = i.mask.1.items * i.mask.1.frames;
    let host = &i.geometry[..i.geometry.len().min(masks * c.grid.plane())];
    symmetric(name, host, plane)?;
    let mut measured = s.vector(c.data())?;
    s.copy(i.y.kspace()?, &mut measured)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut measured)?;
    s.conjugate_coils(c.coils, plane, true, &measured, out)?;
    Ok(measured)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    augment("vcc", s, &i, &mut out[0])?;
    rec.done(s)
}
