//! `mtr`: the magnetisation transfer ratio of an unsaturated and a saturated image.

use super::super::fit::{VALID, map};
use super::*;
use crate::core::error::Error;
use crate::solvers::check::Shape;
use crate::solvers::fit::FIT;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "mtr",
    needs_phase: PhaseNeed::None,
    doc: "MTR = 100 (S0 - S_mt) / S0 of the image series (..., 2, H, W): first without, then with \
          the saturation pulse. It depends on T1 and the transmit field; mtsat removes most of \
          that.",
    citation: "Wolff & Balaban, Magn Reson Med 10:135 (1989)",
    workflows: &[Workflow::Quantitative],
    coupled: &["saturation"],
    outputs: &[map("mtr", "percent"), VALID],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let (frames, coils) = (s.coils.grid.frames, s.coils.coils);
    if frames != 2 || coils != 1 {
        return Err(Error::Value(format!(
            "mtr: needs a series (..., 2, H, W), without then with saturation; got E = {frames}, \
             {coils} coil(s)"
        )));
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let job = Formula {
        rule: Rule::Ratio,
        e: 2,
        coils: 1,
        h_w: g.plane(),
        scale: 100.0,
        per_voxel: false,
        magnitude: true,
        len: 4,
    };
    let table = s.table(4, Some(&[1.0, -1.0, 1.0, 0.0]))?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.formula(&job, &table, None, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
