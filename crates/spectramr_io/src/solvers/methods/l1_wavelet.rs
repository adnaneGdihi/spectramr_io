//! `l1_wavelet`: FISTA on SENSE with the L1 norm of the orthonormal wavelet detail coefficients.

use super::super::Backend;
use super::super::algo::fista::FISTA;
use super::super::check::Shape;
use super::super::measure::INCOHERENCE;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::priors::cycled::{self, Cycled};
use super::super::reg::shifts;
use super::super::reg::wavelet::{self, L1Wavelet};
use super::sparse::{ELASTIC, STOP, WEIGHT, elastic, solve};
use super::{Inputs, Record};
use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::sample::args::Ty;

pub const WAVELET: &[ParamSpec] = &[
    ParamSpec {
        name: "wavelet",
        ty: Ty::Text,
        default: Default::Text("db4"),
        must: Must::OneOf(&["haar", "db2", "db4"]),
        doc: "The orthonormal filter.",
    },
    ParamSpec {
        name: "levels",
        ty: Ty::Int,
        default: Default::Int(3),
        must: Must::AtLeast(1.0),
        doc: "Decomposition levels; H and W must be divisible by 2^levels.",
    },
    ParamSpec {
        name: "threshold_approximation",
        ty: Ty::Bool,
        default: Default::Bool(false),
        must: Must::Any,
        doc: "Threshold the coarse band as well as the details.",
    },
];

pub fn bank(p: &Params) -> Result<Bank> {
    Bank::new(p.text("wavelet")?, p.count("levels")?)
}

pub static META: SolverMeta = SolverMeta {
    name: "l1_wavelet",
    doc: "Compressed-sensing SENSE: argmin 1/2 ||A x - y||^2 + lam ||D Psi x||_1 + \
          mu/2 ||x||^2, Psi an orthonormal periodised wavelet and D its detail coefficients. \
          With shift=\"random\" it minimises nothing: the convergence class is that of \
          shift=\"fixed\", and no item is reported as converged.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Beck and Teboulle, SIAM J Imaging \
               Sci 2:183 (2009)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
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
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: true,
    params: &[
        WEIGHT,
        ELASTIC,
        WAVELET,
        cycled::SHIFT,
        cycled::OPTIONS,
        STOP,
    ],
    refuse: |s, p| {
        shifts::seed("l1_wavelet", p)?;
        levels_fit(s, p)
    },
};

/// Refuses a plane that `levels` does not divide.
pub fn levels_fit(s: &Shape, p: &Params) -> Result<()> {
    bank(p)?.coarse(s.coils.grid.h, s.coils.grid.w).map(|_| ())
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (g, coarse) = (i.coils.grid, p.flag("threshold_approximation")?);
    let n = i.coils.image();
    solve(s, i, p, x, rec, |s, lam| {
        let r = L1Wavelet::new(s, lam, bank(p)?, (g.h, g.w), n, coarse)?;
        let r = Cycled::new(s, r, META.name, p, (g.h, g.w), n)?;
        elastic(s, p, rec, r)
    })
}
