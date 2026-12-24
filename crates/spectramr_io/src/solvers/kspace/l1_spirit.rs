//! `l1_spirit`: the cycles of [`super::spirit_pocs`] with a soft threshold of the wavelet details,
//! one group per coefficient across the coils.

use super::super::check::Shape;
use super::super::meta::*;
use super::super::methods::l1_wavelet::{WAVELET, bank};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Norm, Op, num, per};
use super::super::splitting::joint_l1_wavelet::Joint;
use super::super::splitting::pocs::POCS;
use super::KSPACE;
use super::spirit::refuse_kernel;
use super::spirit_pocs::{KERNEL, QUALITY, STOP, solve};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::methods::{Inputs, Record};

const WEIGHT: &[ParamSpec] = &[ParamSpec {
    name: "lam",
    ty: Ty::Number,
    default: Default::Number(0.002),
    must: Must::AtLeast(0.0),
    doc: "The threshold of each cycle, as a fraction of the item's largest zero-filled coil \
          image value.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "l1_spirit",
    doc: "L1-SPIRiT: SPIRiT's cyclic maps with a soft threshold of the wavelet detail \
          coefficients, their magnitude taken across the coils. Needs incoherent sampling for \
          the threshold to help. It can diverge like spirit_pocs, which max_iter regularises and the status diverged reports. Returns coil k-space.",
    citation: "Lustig & Pauly, Magn Reson Med 64:457 (2010); Murphy et al., IEEE Trans Med \
               Imaging 31:1250 (2012)",
    family: Family::KspaceInterp,
    algorithm: POCS,
    operator: "spirit_consistency",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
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
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: QUALITY,
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[KERNEL, WEIGHT, WAVELET, STOP],
    refuse,
};

/// The kernel's refusals, and a plane the wavelet cannot split, before any fit.
fn refuse(shape: &Shape, p: &Params) -> Result<()> {
    refuse_kernel("l1_spirit", shape, p)?;
    let grid = shape.coils.grid;
    bank(p)?.coarse(grid.h, grid.w).map(drop)
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, g) = (i.coils, i.coils.grid);
    let (weight, coarse) = (p.number("lam")?, p.flag("threshold_approximation")?);
    solve("l1_spirit", s, i, p, out, rec, |s, start| {
        let (bank, plane) = (bank(p)?, (g.h, g.w));
        let corner = bank.coarse(g.h, g.w)?;
        let lam = s.scalars(0.0)?;
        s.measure(Norm::Peak, plane, (0, 0), start, &lam)?;
        s.map(Op::Mul, per(&lam), num(weight), &lam)?;
        let free = if coarse { (0, 0) } else { corner };
        // The cycles only take the prox: no buffer for the value.
        Joint::new(s, bank, plane, free, c.coils, lam, (c.data(), 0)).map(Some)
    })
}
