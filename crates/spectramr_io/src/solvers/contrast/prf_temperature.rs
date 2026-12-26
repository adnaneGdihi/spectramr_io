//! `prf_temperature`: temperature change from the proton resonance frequency shift.

use super::super::fit::VALID;
use super::*;
use crate::core::error::Error;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::FIT;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};

/// Proton gyromagnetic ratio over 2 pi, Hz/T.
const GAMMA_BAR: f64 = 42.577_478_518e6;

pub static META: SolverMeta = SolverMeta {
    name: "prf_temperature",
    needs_phase: PhaseNeed::Complex,
    doc: "Temperature change against the first frame of coil images (..., E, C, H, W): dT = \
          dphi / (2 pi gamma_bar B0 alpha TE), dphi the coil-summed phase steps between \
          successive frames, added up (so a step must stay below pi), phase growing as +2 pi f t. \
          No drift correction: apply thermometry.correct_drift.",
    citation: "Ishihara et al., Magn Reson Med 34:814 (1995)",
    input_domain: Domain::CoilImages,
    workflows: &[Workflow::Quantitative],
    coupled: &["temporal"],
    outputs: &[
        OutputSpec {
            name: "temperature",
            real: true,
            unit: "degC",
            dims: &[Dim::Coupled, Dim::Plane],
        },
        VALID,
    ],
    params: &[&[
        value("te", Default::Required, "Echo time, ms."),
        value("b0", Default::Required, "Main field, T."),
        ParamSpec {
            name: "alpha",
            ty: Ty::Number,
            default: Default::Number(-0.01),
            must: Must::Any,
            doc: "PRF thermal coefficient, ppm/degC, nonzero. Change its sign if the scanner's \
                  phase grows the other way.",
        },
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let frames = s.coils.grid.frames;
    let alpha = p.number("alpha")?;
    if frames < 2 || alpha == 0.0 || !alpha.is_finite() {
        return Err(Error::Value(format!(
            "prf_temperature: needs coil images (..., E, C, H, W) with E >= 2 and alpha != 0; got \
             E = {frames}, alpha {alpha}"
        )));
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let turn = 2.0 * std::f64::consts::PI;
    let scale = 1.0
        / (turn * GAMMA_BAR * p.number("b0")? * p.number("alpha")? * 1e-6 * p.number("te")? * 1e-3);
    let job = Formula {
        rule: Rule::Prf,
        e: g.frames,
        coils: i.coils.coils,
        h_w: g.plane(),
        scale,
        per_voxel: false,
        magnitude: false,
        len: 1,
    };
    let table = s.table(1, Some(&[scale]))?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.formula(&job, &table, None, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
