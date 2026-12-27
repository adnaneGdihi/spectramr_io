//! `wassr`: the water line of a saturation shift referencing Z-spectrum.

use super::super::fit::{RESIDUAL, VALID, map};
use super::cest_asym::OFFSETS;
use super::cest_lorentzian::{lines, shapes};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, LmModel, lm};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Params, value};

pub static META: SolverMeta = SolverMeta {
    name: "wassr",
    needs_phase: PhaseNeed::Sign,
    doc: "One Lorentzian 1 - a / (1 + 4 (o - shift)^2 / width^2) fitted to the Z-spectrum \
          S(o) / S0 of an image series (..., E, H, W) acquired with a short, weak saturation: shift \
          is the water line of the voxel (ppm), the B0 map cest_asym takes.",
    citation: "Kim, Gillen, Landman, Zhou & van Zijl, Magn Reson Med 61:1441 (2009)",
    workflows: &[Workflow::Quantitative],
    coupled: &["offset"],
    arrays: &[OFFSETS],
    outputs: &[
        map("shift", "ppm"),
        map("depth", "ratio"),
        map("width", "ppm"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        lm::var("shift_var", "ppm^2"),
        lm::var("depth_var", "ratio^2"),
        lm::var("width_var", "ppm^2"),
    ],
    params: &[
        &[
            value(
                "ref_ppm",
                Default::Number(100.0),
                "Images at least this far from water are S0 references, ppm.",
            ),
            value(
                "max_residual",
                Default::Number(0.1),
                "A voxel is valid only below this relative residual.",
            ),
        ],
        &[lm::VARIANCE],
        &lm::STOP,
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    shapes("wassr", s, p, 4)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    lines(s, i, p, ("wassr", LmModel::Wassr, [0.0; 3]), out, rec)
}
