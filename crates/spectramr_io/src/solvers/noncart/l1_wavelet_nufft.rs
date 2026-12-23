//! `l1_wavelet_nufft`: `l1_wavelet` on `SenseNufft`.

use super::super::algo::fista::FISTA;
use super::super::meta::*;
use super::super::methods::l1_wavelet::{WAVELET, bank};
use super::super::methods::sparse::{OPTIONS, STOP, Start, WEIGHT, solve_on};
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::super::reg::wavelet::{self, L1Wavelet};
use super::sense_nufft::SenseNufft;
use super::{Ops, TRAJECTORY, off_grid, refuse_trajectory};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "l1_wavelet_nufft",
    doc: "Non-Cartesian compressed-sensing SENSE: argmin 1/2 ||W^(1/2) (N S x - y)||^2 + \
          lam ||D Psi x||_1. The step comes from power iteration.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Beck and Teboulle, SIAM J Imaging \
               Sci 2:183 (2009)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_nufft",
    regularisers: &[wavelet::PAIR],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::NonCartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Maps],
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[TRAJECTORY],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, WAVELET, OPTIONS, STOP],
    refuse: |s, p| {
        refuse_trajectory("l1_wavelet_nufft", s)?;
        bank(p)?.coarse(s.coils.grid.h, s.coils.grid.w).map(|_| ())
    },
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let (g, coarse) = (i.coils.grid, p.flag("threshold_approximation")?);
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let from = Start {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
        scaled: true,
    };
    solve_on(s, &mut a, from, p, &mut out[0], rec, |s, lam| {
        L1Wavelet::new(s, lam, bank(p)?, (g.h, g.w), g.n(), coarse)
    })
}
