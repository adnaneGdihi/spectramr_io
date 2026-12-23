//! `ac_loraks`: AC-LORAKS with the S matrix. The null space is that of the calibration block of the
//! coils beside their mirrored conjugates, and CG fills the unsampled values as `pruno` does.

use super::super::meta::*;
use super::super::params::{ParamSpec, Params};
use super::nullspace::Ops;
use super::pruno;
use super::spirit::kernels_fit;
use crate::core::error::Result;
use crate::solvers::check::Shape;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::types::Coils;

const KERNEL: &[ParamSpec] = &pruno::kernel(0.1);

pub static META: SolverMeta = SolverMeta {
    name: "ac_loraks",
    doc: "AC-LORAKS with the S matrix of all coils: the null vectors of the calibration block of \
          the k-space and its mirrored conjugate are kernels that give nothing on consistent data, \
          and CG finds the unsampled values on which they give least. Gains from a smooth image \
          phase. The mirror is taken about each item's k-space peak (mirror_centre_row, \
          mirror_centre_column), which must lie two samples inside the calibration block. The block \
          used is where the mask and its mirror both sample. For the C \
          matrix use pruno. Returns coil k-space.",
    citation: "Haldar, ISBI 2015, 662; Haldar, IEEE Trans Med Imaging 33:668 (2014)",
    operator: "loraks_null_operations",
    family: Family::StructuredLowRank,
    refuse,
    quality: &[],
    params: &[KERNEL, pruno::STOP],
    ..pruno::META
};

fn refuse(shape: &Shape, p: &Params) -> Result<()> {
    pruno::refuse_as("ac_loraks", shape, p)?;
    let c = shape.coils;
    kernels_fit(
        "ac_loraks",
        Coils {
            coils: 2 * c.coils,
            ..c
        },
    )
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    pruno::fill(s, i, p, out, rec, true)
}
