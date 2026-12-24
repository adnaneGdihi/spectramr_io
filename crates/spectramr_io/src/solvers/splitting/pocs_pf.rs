//! `pocs_pf`: POCS partial Fourier.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::super::params::{ParamSpec, stop};
use super::super::reg::Prox;
use super::super::space::{Lead, Space, num};
use super::Set;
use super::partial_fourier::{AXIS, QUALITY, WORKFLOWS, finish, no_maps, phase};
use super::partial_output::COIL_IMAGES;
use super::pocs::{POCS, Pocs};
use crate::core::error::Result;
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "pocs_pf",
    doc: "POCS partial Fourier: alternately the image takes the low-resolution phase and its k-space the measured lines. On low-SNR data such as a single M4Raw repetition it can do worse than zero filling.",
    citation: "Haacke, Lindskog and Lin, J Magn Reson 92:126 (1991)",
    family: Family::Projection,
    algorithm: POCS,
    operator: "partial_fourier",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::CoilImages,
    output_domain: Domain::CoilImages,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::PartialFourier,
    accel_limit: "sampled fraction above 1/2",
    workflows: WORKFLOWS,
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
    outputs: &[COIL_IMAGES],
    quality: QUALITY,
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[AXIS, STOP],
    refuse: no_maps,
};

const STOP: &[ParamSpec] = &stop(10, 0.0, 1e-6);

/// `x = |x| p`.
struct Phase<S: Space> {
    p: S::Vector,
}

/// `x = F^H(M y + (1 - M) F x)`.
pub(in crate::solvers) struct Data<S: Space> {
    coils: crate::solvers::space::Coils,
    mask: (S::Weights, Lead),
    my: S::Vector,
    k: S::Vector,
    /// Scratch of `fft2c` on `coils`, free between two calls of the prox.
    pub(in crate::solvers) tmp: S::Vector,
}

impl<S: Space> Data<S> {
    /// `my = M y`, the measured samples.
    pub(in crate::solvers) fn new(
        s: &S,
        coils: crate::solvers::space::Coils,
        mask: (S::Weights, Lead),
        my: S::Vector,
        tmp: S::Vector,
    ) -> Result<Self> {
        Ok(Data {
            k: s.vector(coils.data())?,
            coils,
            mask,
            my,
            tmp,
        })
    }
}

impl<S: Backend> Prox<S> for Phase<S> {
    fn value(&mut self, s: &S, _: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.map(crate::solvers::space::Op::Add, num(0.0), num(0.0), out)
    }

    fn prox(&mut self, s: &S, _: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.project(Set::Modulus, Some(&self.p), x)
    }
}

impl<S: Backend> Prox<S> for Data<S> {
    fn value(&mut self, s: &S, _: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.map(crate::solvers::space::Op::Add, num(0.0), num(0.0), out)
    }

    fn prox(&mut self, s: &S, _: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        let plane = (self.coils.grid.h, self.coils.grid.w);
        s.fft2c(plane, false, x, &mut self.tmp)?;
        s.copy(x, &mut self.k)?;
        s.weigh(&self.coils, (&self.mask.0, self.mask.1), &mut self.k)?;
        s.axpby(num(-1.0), &self.k, num(1.0), x)?;
        s.axpby(num(1.0), &self.my, num(1.0), x)?;
        s.fft2c(plane, true, x, &mut self.tmp)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (c, plane) = (i.coils, (i.coils.grid.h, i.coils.grid.w));
    let mut tmp = s.vector(c.data())?;
    let phasor = phase(s, &i, p, &mut tmp)?;
    let mut my = s.vector(c.data())?;
    s.copy(i.y.kspace()?, &mut my)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut my)?;
    let mut start = s.vector(c.data())?;
    s.copy(&my, &mut start)?;
    s.fft2c(plane, true, &mut start, &mut tmp)?;
    let mut data = Data::new(s, c, i.mask, my, tmp)?;
    let mut turn = Phase { p: phasor };
    let rule = p.rule(S::HOST)?;
    let mut f = Pocs::start(s, c.data(), rule, &start)?;
    f.advance(s, rule.max_iter, &mut [&mut turn, &mut data])?;
    s.copy(&f.x, x)?;
    rec.gate(s, &f.gate)?;
    finish(s, p, &turn.p, x)
}
