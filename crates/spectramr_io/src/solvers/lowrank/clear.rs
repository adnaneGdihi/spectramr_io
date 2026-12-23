//! `clear`: calibrationless reconstruction of one image per coil, locally low rank across the
//! coils. It is `llr` with the coils in the frames' place and no maps.

use super::Ops;
use super::llr;
use super::reg;
use super::shared::LAM;
use crate::core::error::{Error, Result};
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;
use crate::solvers::reg::shifts;
use crate::solvers::types::Coils;

const COIL_IMAGES: OutputSpec = OutputSpec {
    name: "coil_images",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coils, Dim::Plane],
};

pub static META: SolverMeta = SolverMeta {
    name: "clear",
    doc: "Calibrationless parallel imaging: one image per coil, the pixels-by-coils matrix of \
          every block of low rank: argmin 1/2 sum_c ||M F x_c - y_c||^2 + lam sum_b ||C_b(x)||_*.",
    citation: "Trzasko and Manduca, Asilomar 2011, 75",
    operator: "sampling",
    output_domain: Domain::CoilImages,
    workflows: RECONSTRUCTED,
    coupled: &[],
    required: &[Input::Mask],
    optional: &[Input::Weights],
    quality: &[],
    regularisers: &[reg::PAIR],
    outputs: &[COIL_IMAGES],
    params: &[LAM, llr::BLOCKS, OPTIONS, STOP],
    refuse,
    ..llr::META
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    frames(s.coils.coils, s.coils.grid.frames)?;
    shifts::seed("clear", p).map(|_| ())
}

fn frames(coils: usize, frames: usize) -> Result<()> {
    if frames != 1 || !(2..=super::MAX_FRAMES).contains(&coils) {
        return Err(Error::Value(format!(
            "clear: couples 2 to {} coils of one frame, got {coils} coils and {frames} frames",
            super::MAX_FRAMES
        )));
    }
    Ok(())
}

pub fn run<S: Ops>(
    s: &S,
    mut i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let c = i.coils;
    frames(c.coils, c.grid.frames)?;
    let mut grid = c.grid;
    grid.frames = c.coils;
    i.coils = Coils {
        grid,
        coils: 1,
        ..c
    };
    llr::run(s, i, p, out, rec)
}
