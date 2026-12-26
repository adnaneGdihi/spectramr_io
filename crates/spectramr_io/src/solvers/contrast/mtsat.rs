//! `mtsat`: the MT saturation of Helms from PD, T1 and MT weighted spoiled gradient echoes.

use super::super::fit::{VALID, axis_array, axis_values, map};
use super::*;
use crate::core::error::Error;
use crate::solvers::check::Shape;
use crate::solvers::fit::FIT;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "mtsat",
    needs_phase: PhaseNeed::None,
    doc: "MT saturation delta (percent) from the image series (..., 3, H, W) in the order PD, T1, \
          MT weighted: R1 and the amplitude A from the first two (small flip angle), then delta = \
          (A alpha_MT / S_MT - 1) R1 TR_MT - alpha_MT^2 / 2. An optional b1 map scales the flip \
          angles.",
    citation: "Helms, Dathe, Kallenberg & Dechent, Magn Reson Med 60:1396 (2008)",
    workflows: &[Workflow::Quantitative],
    coupled: &["saturation"],
    arrays: &[
        axis_array(
            "flip_angle",
            "deg",
            "Flip angles of PD, T1 and MT, in (0, 90).",
        ),
        axis_array("tr", "ms", "Repetition times of PD, T1 and MT."),
        ArraySpec::real("b1", 2, "Achieved over nominal flip angle, (H, W).")
            .in_unit("ratio")
            .optional()
            .per_item(),
    ],
    outputs: &[
        map("mtsat", "percent"),
        map("r1", "1/s"),
        map("amplitude", "as_input"),
        VALID,
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let (g, coils) = (s.coils.grid, s.coils.coils);
    let b1 = s.array("b1").map(|d| &d[d.len() - 2..]);
    if g.frames != 3
        || coils != 1
        || s.array("flip_angle") != Some(&[3])
        || s.array("tr") != Some(&[3])
        || b1.is_some_and(|d| d != [g.h, g.w])
    {
        return Err(Error::Value(format!(
            "mtsat: needs a series (..., 3, H, W) of PD, T1 and MT, three flip angles and TRs and \
             b1 of ({}, {}); got E = {}, {coils} coil(s), b1 {b1:?}",
            g.h, g.w, g.frames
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
    let angles = axis_values(s, &i, ("mtsat", "flip_angle"), (1, 0.0))?;
    let tr = axis_values(s, &i, ("mtsat", "tr"), (1, 0.0))?;
    let table = match (angles, tr) {
        (Some(a), Some(tr)) => {
            if a.iter().any(|&a| a <= 0.0 || a >= 90.0)
                || tr.contains(&0.0)
                || a[0] / tr[0] == a[1] / tr[1]
            {
                return Err(Error::Value(format!(
                    "mtsat: needs flip angles in (0, 90), TR > 0 and a T1 weighting that differs \
                     from the PD weighting; got {a:?} deg, {tr:?} ms"
                )));
            }
            let t: Vec<f64> = (a.iter().map(|a| a.to_radians()))
                .chain(tr.iter().map(|t| t * 1e-3))
                .collect();
            Some(t)
        }
        _ => None,
    };
    let job = Formula {
        rule: Rule::MtSat,
        e: 3,
        coils: 1,
        h_w: g.plane(),
        scale: 1.0,
        per_voxel: false,
        magnitude: false,
        len: 6,
    };
    let table = s.table(6, table.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    let aux = i.real("b1").map(|b| b.0);
    s.formula(&job, &table, aux, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
