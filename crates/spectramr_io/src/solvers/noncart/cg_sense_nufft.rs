//! `cg_sense_nufft`: `cg_sense` on `SenseNufft`, with the Toeplitz normal operator.

use super::super::algo::cg::CG;
use super::super::meta::*;
use super::super::methods::cg_sense::{STOP, WEIGHT, cg_on};
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::super::reg::l2;
use super::sense_nufft::SenseNufft;
use super::{NUFFT, Ops, off_grid, refuse_trajectory};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "cg_sense_nufft",
    doc: "Non-Cartesian least-squares SENSE: argmin 1/2 ||W^(1/2) (N S x - y)||^2 + \
          mu/2 ||x - x_ref||^2, N the unnormalised NUFFT, W the weights (1 without).",
    citation: "Pruessmann et al., Magn Reson Med 46:638 (2001)",
    family: Family::LinearLs,
    algorithm: CG,
    regularisers: &[l2::PAIR],
    accel_limit: "none hard; mu regularises where the samples leave the image undetermined",
    map_sets: Axis::Independent,
    optional: &[
        Input::Weights,
        Input::ReferenceImage,
        Input::InitialImage,
        Input::Adjoint,
    ],
    linear: true,
    convergence: Convergence::LinearSystem,
    params: &[WEIGHT, STOP],
    refuse: |s, _| refuse_trajectory("cg_sense_nufft", s),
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
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    cg_on(s, &mut a, (i.y, i.x_init, i.x_ref), p, &mut out[0], rec)
}
