//! `pogm_l1_wavelet`: POGM on the objective of `l1_wavelet`.

use super::super::meta::*;
use super::super::methods::l1_wavelet::{self, WAVELET, bank};
use super::super::methods::sparse::WEIGHT;
use super::super::methods::{Inputs, Record, Stat};
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::reg::wavelet::{self, L1Wavelet};
use super::super::space::{num, per};
use super::pogm::{POGM, Pogm};
use super::shared::{Problem, problem};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::ops::Operator;

const STOP: &[ParamSpec] = &stop(100, 1e-4, 1e-6);
const COARSE: &[ParamSpec] = &[ParamSpec {
    name: "lipschitz",
    ty: Ty::Maybe(&Ty::Number),
    default: Default::None,
    must: Must::Above(0.0),
    doc: "A bound of ||A||^2, whose inverse is the step; None takes the operator's own.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "pogm_l1_wavelet",
    doc: "l1_wavelet by POGM: the objective of FISTA with a worst-case bound about half as large.",
    citation: "Taylor, Hendrickx and Glineur, SIAM J Optim 27:1283 (2017); Kim and Fessler, J \
               Optim Theory Appl 178:240 (2018)",
    family: Family::Proximal,
    algorithm: POGM,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR],
    tier: 2,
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
    params: &[WEIGHT, WAVELET, COARSE, STOP],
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
    let (g, y) = (i.coils.grid, i.y);
    let zero_start = i.x_init.is_none();
    let Problem { mut a, b, lam, .. } = problem(s, i, p, x, rec, false)?;
    // Refused below the operator's own bound; zero maps keep 0 and so `no_signal`.
    if let Some(l) = p.maybe("lipschitz")? {
        rec.norm2(s, &mut a, Some(l))?;
    }
    if zero_start {
        s.copy(&b, x)?;
    }
    let step = rec.at(Stat::Step);
    s.map(
        crate::solvers::space::Op::Div,
        num(1.0),
        per(rec.at(Stat::Lipschitz)),
        step,
    )?;
    let coarse = p.flag("threshold_approximation")?;
    let n = Operator::<S>::image_len(&a);
    let mut r = L1Wavelet::new(s, lam, bank(p)?, (g.h, g.w), g.n(), coarse)?;
    let rule = p.rule(S::HOST)?;
    let mut f = Pogm::start(s, n, rule, &b, step, x)?;
    f.advance(s, rule.max_iter, (&mut a, &mut r), &b, step)?;
    s.copy(&f.x, x)?;
    rec.gate(s, &f.gate)?;
    rec.objective(s, &mut a, (x, y), Some(&mut r))
}
