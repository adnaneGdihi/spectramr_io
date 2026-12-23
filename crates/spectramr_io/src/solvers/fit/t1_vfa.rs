//! `t1_vfa`: DESPOT1, the straight line of the spoiled gradient echo at several flip angles.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const ARRAYS: &[ArraySpec] = &[
    axis_array("flip_angle", "deg", "Nominal flip angles, in (0, 180)."),
    ArraySpec::real("b1", 2, "Achieved over nominal flip angle, (H, W).")
        .in_unit("ratio")
        .optional()
        .per_item(),
];

pub(super) const fn value(name: &'static str, default: Default, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default,
        must: Must::Above(0.0),
        doc,
    }
}

pub(super) const SEQUENCE: [ParamSpec; 4] = [
    value(
        "tr",
        Default::Required,
        "Repetition time of every image, ms.",
    ),
    value("t1_min", Default::Number(10.0), "Smallest valid T1, ms."),
    value(
        "t1_max",
        Default::Number(1e4),
        "r1 may reach -1 / t1_max, so that noise about a long T1 is not cut.",
    ),
    value(
        "max_residual",
        Default::Number(0.15),
        "A voxel is valid only below this relative residual; 2 angles leave none.",
    ),
];

pub static META: SolverMeta = SolverMeta {
    name: "t1_vfa",
    doc: "T1 of magnitude images at several flip angles (DESPOT1): the linear form \
          S / sin a = E1 S / tan a + M0 (1 - E1), with an optional B1 map. Biased under noise; \
          t1_vfa_lm fits the signal itself.",
    citation: "Deoni, Rutt & Peters, Magn Reson Med 49:515 (2003)",
    signal_model: Some("spgr"),
    coupled: &["flip_angle"],
    arrays: ARRAYS,
    outputs: &[
        map("t1", "ms"),
        map("m0", "as_input"),
        map("r1", "1/ms"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
    ],
    params: &[&SEQUENCE, &[lm::FLOOR]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    shapes("t1_vfa", s, p)
}

/// At least two angles, one transmit value per pixel, `t1_min < t1_max`.
pub(super) fn shapes(method: &str, s: &Shape, p: &Params) -> Result<()> {
    axis_len(method, s, "flip_angle", 2)?;
    let g = s.coils.grid;
    let b1 = s.array("b1").map(|d| &d[d.len() - 2..]);
    let ordered = p.number("t1_min")? < p.number("t1_max")?;
    if g.frames > MAX_E || b1.is_some_and(|d| d != [g.h, g.w]) || !ordered {
        return Err(Error::Value(format!(
            "{method}: needs E <= {MAX_E}, b1 of ({}, {}) and t1_min < t1_max; got E = {}, b1 {b1:?}",
            g.h, g.w, g.frames
        )));
    }
    Ok(())
}

/// The job of `max_iter` iterations from the linear fit.
pub(super) fn solve<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    (method, max_iter, gtol, xtol): (&str, u32, f64, f64),
    variance: bool,
    (out, rec): (&mut [S::Vector], &Record<S>),
) -> Result<()> {
    let g = i.coils.grid;
    let angles = axis_values(s, i, (method, "flip_angle"), (2, 0.0))?;
    if let Some(a) = &angles
        && a.iter().any(|&a| a <= 0.0 || a >= 180.0)
    {
        return Err(Error::Value(format!(
            "{method}: flip_angle must lie in (0, 180) degrees; got {a:?}"
        )));
    }
    let tr = p.number("tr")?;
    let consts = angles.map(|a| {
        std::iter::once(tr)
            .chain(a.iter().map(|a| a.to_radians()))
            .collect()
    });
    let job = Lm {
        model: LmModel::Vfa,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        floor: p.number("eps")?,
        variance,
    };
    let r1 = (-1.0 / p.number("t1_max")?, 1.0 / p.number("t1_min")?);
    let bounds = [(0.0, f64::INFINITY), r1];
    let aux = i.real("b1").map(|b| b.0);
    lm::solve(
        s,
        &job,
        &bounds,
        consts,
        (aux, i.y.kspace()?),
        (g, out),
        rec,
    )
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, &i, p, ("t1_vfa", 0, 0.0, 0.0), false, (out, rec))
}
