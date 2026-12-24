//! `joint_l1_wavelet`: FISTA on SENSE with the `L2,1` norm of the wavelet detail coefficients,
//! grouped across the frames (contrasts, echoes, time) of an item.

use super::super::meta::*;
use super::super::methods::l1_wavelet::{self, WAVELET, bank};
use super::super::methods::sparse::{OPTIONS, STOP, WEIGHT, solve};
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::super::reg::{Pair, Prox};
use super::super::space::{Corner, Norm, Op, Space, num, per};
use super::Group;
use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::solvers::Backend;

pub const PAIR: Pair = Pair {
    g: "l21_of_details",
    transform: "orthonormal_wavelet",
    exact_prox: true,
    quadratic: false,
};

pub(in crate::solvers) struct Joint<S: Space> {
    lam: S::Scalars,
    t: S::Scalars,
    bank: Bank,
    taps: S::Weights,
    plane: (usize, usize),
    free: Corner,
    frames: usize,
    coef: S::Vector,
    tmp: S::Vector,
}

impl<S: Space> Joint<S> {
    /// The norm over `frames` planes of `plane` of `n` elements per item, thresholded by `lam`
    /// outside `free`; `coef` elements are held for [`Prox::value`], 0 when only the prox runs.
    pub(in crate::solvers) fn new(
        s: &S,
        bank: Bank,
        plane: (usize, usize),
        free: Corner,
        frames: usize,
        lam: S::Scalars,
        (n, coef): (usize, usize),
    ) -> Result<Self> {
        Ok(Joint {
            t: s.scalars(0.0)?,
            taps: s.weights(&bank.taps())?,
            coef: s.vector(coef)?,
            tmp: s.vector(n)?,
            lam,
            bank,
            plane,
            free,
            frames,
        })
    }
}

impl<S: Backend> Prox<S> for Joint<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.copy(x, &mut self.coef)?;
        let (b, t) = (&self.bank, &self.taps);
        s.wavelet(b, t, self.plane, false, &mut self.coef, &mut self.tmp)?;
        let (plane, free) = (self.plane, self.free);
        s.group(
            num(0.0),
            self.frames,
            Group::Norm,
            plane,
            free,
            &mut self.coef,
        )?;
        s.measure(Norm::One, plane, free, &self.coef, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        let (b, t) = (&self.bank, &self.taps);
        s.wavelet(b, t, self.plane, false, x, &mut self.tmp)?;
        s.group(
            per(&self.t),
            self.frames,
            Group::Soft,
            self.plane,
            self.free,
            x,
        )?;
        s.wavelet(b, t, self.plane, true, x, &mut self.tmp)
    }
}

/// The regimes whose data has a second dim to group over.
const COUPLED: &[Workflow] = &[
    Workflow::Quantitative,
    Workflow::Fingerprinting,
    Workflow::Functional,
    Workflow::DiffusionWeighted,
    Workflow::Perfusion,
    Workflow::Flow,
    Workflow::Dynamic,
];

pub static META: SolverMeta = SolverMeta {
    name: "joint_l1_wavelet",
    doc: "Joint sparsity across frames: argmin 1/2 ||A x - y||^2 + lam ||D Psi x||_{2,1}, one \
          group per wavelet coefficient over the last leading dim.",
    citation: "Otazo, Kim, Axel and Sodickson, Magn Reson Med 64:767 (2010); Majumdar and Ward, \
               Magn Reson Imaging 29:408 (2011)",
    family: Family::Proximal,
    algorithm: crate::solvers::algo::fista::FISTA,
    operator: "sense_cartesian",
    regularisers: &[PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: COUPLED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &["frame"],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: l1_wavelet::META.quality,
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, WAVELET, OPTIONS, STOP],
    refuse: l1_wavelet::levels_fit,
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (g, coarse) = (i.coils.grid, p.flag("threshold_approximation")?);
    solve(s, i, p, x, rec, |s, lam| {
        let (bank, plane) = (bank(p)?, (g.h, g.w));
        let corner = bank.coarse(g.h, g.w)?;
        let free = if coarse { (0, 0) } else { corner };
        Joint::new(s, bank, plane, free, g.frames, lam, (g.n(), g.n()))
    })
}
