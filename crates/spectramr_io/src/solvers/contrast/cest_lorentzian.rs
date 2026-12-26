//! `cest_lorentzian`: water, amide and NOE lines of a Z-spectrum.

use super::super::fit::{RESIDUAL, VALID, axis_len, map};
use super::cest_asym::{OFFSETS, split};
use super::*;
use crate::core::error::Error;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, Lm, LmModel, MAX_ROWS, lm};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};

const fn centre(name: &'static str, default: f64) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Any,
        doc: "Line position from water, ppm.",
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "cest_lorentzian",
    needs_phase: PhaseNeed::Sign,
    doc: "Z(o) = 1 - sum of Lorentzians of water, amide (amide_ppm) and NOE (noe_ppm) fitted to \
          the Z-spectrum S(o) / S0 of an image series (..., E, H, W). The water shift is fitted \
          and the pools move with it, so no separate B0 correction is needed.",
    citation: "Zaiss, Schmitt & Bachert, J Magn Reson 211:149 (2011)",
    workflows: &[Workflow::Quantitative],
    coupled: &["offset"],
    arrays: &[OFFSETS],
    outputs: &[
        map("shift", "ppm"),
        map("water", "ratio"),
        map("water_width", "ppm"),
        map("amide", "ratio"),
        map("amide_width", "ppm"),
        map("noe", "ratio"),
        map("noe_width", "ppm"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        lm::var("shift_var", "ppm^2"),
        lm::var("water_var", "ratio^2"),
        lm::var("water_width_var", "ppm^2"),
        lm::var("amide_var", "ratio^2"),
        lm::var("amide_width_var", "ppm^2"),
        lm::var("noe_var", "ratio^2"),
        lm::var("noe_width_var", "ppm^2"),
    ],
    params: &[
        &[
            centre("amide_ppm", 3.5),
            centre("noe_ppm", -3.5),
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

/// A series `(..., E, H, W)` of `least` to `MAX_ROWS` offsets.
pub(super) fn shapes(method: &str, s: &Shape, p: &Params, least: usize) -> Result<()> {
    lm::stopping(method, p)?;
    axis_len(method, s, "offsets", least)?;
    let e = s.coils.grid.frames;
    if e > MAX_ROWS {
        return Err(Error::Value(format!(
            "{method}: needs E <= {MAX_ROWS}; got {e}"
        )));
    }
    Ok(())
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    shapes("cest_lorentzian", s, p, 9)
}

/// Fits the Lorentzian `model` with lines at `centres` from water.
pub(super) fn lines<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    (method, model, centres): (&str, LmModel, [f64; 3]),
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let e = g.frames;
    let (max_iter, gtol, xtol) = lm::stopping(method, p)?;
    let offsets = i
        .real("offsets")
        .ok_or_else(|| Error::Value(format!("{method}: requires the array offsets")))?;
    let offsets = s.host(offsets.0)?;
    let ref_ppm = p.number("ref_ppm")?;
    // While measuring there are no offsets and the bounds are not read.
    let mut range = (-1.0, 1.0);
    let consts = offsets
        .map(|o| -> Result<Vec<f64>> {
            let (refs, spectrum) = split(method, &o, ref_ppm)?;
            let sorted: Vec<f64> = spectrum.iter().map(|&k| o[k as usize]).collect();
            range = (sorted[0], sorted[sorted.len() - 1]);
            let mut c = centres.to_vec();
            c.extend([refs.len() as f64, spectrum.len() as f64]);
            for mut part in [refs, spectrum, sorted] {
                part.resize(e, 0.0);
                c.extend(part);
            }
            Ok(c)
        })
        .transpose()?;
    let job = Lm {
        model,
        e,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        floor: -1.0,
        variance: p.flag("variance")?,
    };
    let widest = 4.0 * (range.1 - range.0);
    // A pool amplitude may go slightly below 0, so that noise about no pool is not cut.
    let pools = [(-0.2, 1.2), (0.2, 20.0)];
    let mut bounds = vec![range, (0.05, 1.2), (0.1, widest)];
    if model == LmModel::CestLorentzians {
        bounds.extend(pools);
        bounds.extend(pools);
    }
    lm::solve(
        s,
        &job,
        &bounds,
        consts,
        (None, i.y.kspace()?),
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
    let centres = [0.0, p.number("amide_ppm")?, p.number("noe_ppm")?];
    let how = ("cest_lorentzian", LmModel::CestLorentzians, centres);
    lines(s, i, p, how, out, rec)
}
