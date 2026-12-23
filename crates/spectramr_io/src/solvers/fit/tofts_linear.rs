//! `tofts_linear`: the extended Tofts model in its linear form.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

/// Real residuals the engine holds.
const MAX_FRAMES: usize = 2 * MAX_E;

pub(super) const ARRAYS: &[ArraySpec] = &[
    axis_array("time", "s", "Frame times, uniform."),
    axis_array("aif", "as_input", "Plasma concentration at the same times."),
];

pub(super) const SEQUENCE: [ParamSpec; 3] = [
    ParamSpec {
        name: "vp",
        ty: Ty::Bool,
        default: Default::Bool(true),
        must: Must::Any,
        doc: "Fit the plasma fraction (extended Tofts); else vp = 0 (standard Tofts).",
    },
    ParamSpec {
        name: "vp_min",
        ty: Ty::Number,
        default: Default::Number(0.05),
        must: Must::AtLeast(0.0),
        doc: "vp may reach -vp_min, so that noise about no plasma is not cut.",
    },
    ParamSpec {
        name: "max_residual",
        ty: Ty::Number,
        default: Default::Number(0.5),
        must: Must::Above(0.0),
        doc: "A voxel is valid only below this relative residual.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "tofts_linear",
    doc: "Ktrans, ve and vp of a concentration series from the linear form C = (Ktrans + kep vp) \
          I[Cp] - kep I[C] + vp Cp. Biased under noise; tofts_lm fits the convolution itself.",
    citation: "Murase, Magn Reson Med 51:858 (2004)",
    workflows: &[Workflow::Perfusion],
    signal_model: Some("extended_tofts"),
    coupled: &["temporal"],
    arrays: ARRAYS,
    outputs: &[
        map("ktrans", "1/s"),
        map("ve", "ratio"),
        map("vp", "ratio"),
        map("kep", "1/s"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
    ],
    params: &[&SEQUENCE],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    frames("tofts_linear", s, 4, MAX_FRAMES)
}

/// `least <= E <= most` and one time and one arterial value per frame.
pub(super) fn frames(method: &str, s: &Shape, least: usize, most: usize) -> Result<()> {
    axis_len(method, s, "time", least)?;
    axis_len(method, s, "aif", least)?;
    let e = s.coils.grid.frames;
    if e > most {
        return Err(Error::Value(format!(
            "{method}: needs E <= {most}; got {e}"
        )));
    }
    Ok(())
}

/// The frame times on the host and their step; refuses times that are not uniform and increasing.
pub(super) fn uniform<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    method: &str,
) -> Result<Option<(Vec<f64>, f64)>> {
    let Some(t) = axis_values(s, i, (method, "time"), (4, f64::MIN))? else {
        return Ok(None);
    };
    let dt = (t[t.len() - 1] - t[0]) / (t.len() - 1) as f64;
    let off = t.windows(2).any(|w| (w[1] - w[0] - dt).abs() > 1e-3 * dt);
    if dt <= 0.0 || off {
        return Err(Error::Value(format!(
            "{method}: time must increase in equal steps; got {t:?}"
        )));
    }
    Ok(Some((t, dt)))
}

/// The arterial input on the host: finite and somewhere positive.
pub(super) fn arterial<S: Ops>(s: &S, i: &Inputs<S>, method: &str) -> Result<Option<Vec<f64>>> {
    let w = i
        .real("aif")
        .ok_or_else(|| Error::Value(format!("{method}: requires the array aif")))?;
    let cp = s.host(w.0)?;
    if let Some(cp) = &cp
        && (cp.iter().any(|v| !v.is_finite()) || !cp.iter().any(|&v| v > 0.0))
    {
        return Err(Error::Value(format!(
            "{method}: aif must be finite and somewhere positive"
        )));
    }
    Ok(cp)
}

pub(super) fn solve<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    (method, max_iter, gtol, xtol): (&str, u32, f64, f64),
    variance: bool,
    (out, rec): (&mut [S::Vector], &Record<S>),
) -> Result<()> {
    let g = i.coils.grid;
    let time = uniform(s, i, method)?;
    let cp = arterial(s, i, method)?;
    let consts = match (time, cp) {
        (Some((_, dt)), Some(cp)) => Some(std::iter::once(dt).chain(cp).collect()),
        _ => None,
    };
    let model = match p.flag("vp")? {
        true => LmModel::Tofts,
        false => LmModel::ToftsNoVp,
    };
    let job = Lm {
        model,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        // A concentration curve starts at 0.
        floor: -1.0,
        variance,
    };
    let bounds = [(0.0, 0.1), (1e-3, 1.0), (-p.number("vp_min")?, 1.0)];
    let data = (None, i.y.kspace()?);
    lm::solve(s, &job, &bounds, consts, data, (g, out), rec)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, &i, p, ("tofts_linear", 0, 0.0, 0.0), false, (out, rec))
}
