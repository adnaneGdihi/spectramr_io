//! `ac_loraks`: AC-LORAKS with the S matrix. The null space is that of the calibration block of the
//! coils beside their mirrored conjugates, and CG fills the unsampled values as `pruno` does.

use super::super::meta::*;
use super::super::params::{ParamSpec, Params};
use super::geometry::calibration_block;
use super::mirrored::Planes;
use super::noise::over_coils;
use super::nullspace::Ops;
use super::pruno;
use super::spirit::kernels_fit;
use crate::core::error::Result;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::UNPARTNERED;
use crate::solvers::lowrank::dense::Hankel;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::types::Coils;

const KERNEL: &[ParamSpec] = &pruno::kernel(0.1);

pub static META: SolverMeta = SolverMeta {
    name: "ac_loraks",
    doc: "AC-LORAKS with the S matrix of all coils: the null vectors of the calibration block of \
          the k-space and its mirrored conjugate are kernels that give nothing on consistent data, \
          and CG finds the unsampled values on which they give least. Gains from a smooth image \
          phase. The mirror is taken about each item's k-space peak (mirror_centre_row, \
          mirror_centre_column), which must lie two samples inside the sampled block around it. The \
          block that calibrates is where the mask and its mirror both sample. A sample whose \
          mirror falls off the grid gets no phase constraint (unpartnered_share). For the C matrix \
          use pruno. Returns coil k-space.",
    citation: "Haldar, ISBI 2015, 662; Haldar, IEEE Trans Med Imaging 33:668 (2014)",
    operator: "loraks_null_operations",
    family: Family::StructuredLowRank,
    refuse,
    quality: &[
        QualityReq::new("reduction_over_coils", Limit::AtMost(1.0), over_twice_coils).raises(),
        QualityReq::new(
            "calibration_equations_per_unknown",
            Limit::AtLeast(2.0),
            equations,
        ),
        UNPARTNERED,
    ],
    params: &[KERNEL, pruno::STOP],
    ..pruno::META
};

/// The mirrored conjugates count as coils.
fn over_twice_coils(l: &Look) -> f64 {
    over_coils(l) / 2.0
}

/// Calibration windows over the unknowns, in the block the mask and its mirror about the grid's
/// centre both sample: the peak itself needs the data.
fn equations(l: &Look) -> f64 {
    let (Ok(wh), Ok(ww)) = (l.params.count("window_h"), l.params.count("window_w")) else {
        return 0.0;
    };
    let (h, w) = l.plane;
    let g = Hankel {
        coils: l.coils,
        h,
        w,
        kernel: (1, 1),
    };
    let both = Planes::new(&l.mask[..h * w], &g, &[(h / 2, w / 2)]).symmetric;
    let block = calibration_block(&both, l.plane, (wh, ww));
    block.windows((wh, ww)) as f64 / (wh * ww * 2 * l.coils).max(1) as f64
}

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
