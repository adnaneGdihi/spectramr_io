//! `r2star_b0_lm`: R2* and the field of complex multi-echo images, fitted together.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

const fn rate(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Any,
        doc,
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "r2star_b0_lm",
    doc: "s(TE) = c exp((-R2* + i 2 pi f) TE) of complex echoes (no bipolar phase term) by \
          Levenberg-Marquardt. Start: f from the phase steps of the closest echoes (unambiguous \
          below alias_limit), R2* log-linear, c by least squares.",
    citation: "Marquardt, J SIAM 11:431 (1963)",
    signal_model: Some("monoexp_decay"),
    arrays: &[axis_array(
        "te",
        "ms",
        "Echo times, increasing, at least 3.",
    )],
    outputs: &[
        map("r2star", "1/ms"),
        map("b0", "Hz"),
        map("s0", "as_input"),
        map("phase0", "rad"),
        RESIDUAL,
        VALID,
        map("r2star_var", "1/ms^2"),
        map("b0_var", "Hz^2"),
        map("s0_var", "as_input^2"),
        map("phase0_var", "rad^2"),
        OutputSpec {
            name: "alias_limit",
            real: true,
            unit: "Hz",
            dims: &[],
        },
    ],
    params: &[
        &[
            rate(
                "r2star_min",
                -0.02,
                "Lower bound of R2*, 1/ms; below 0 so noise about a slow decay is not cut.",
            ),
            rate("r2star_max", 2.0, "Upper bound of R2*, 1/ms."),
            ParamSpec {
                name: "significance",
                ty: Ty::Number,
                default: Default::Number(0.005),
                must: Must::Above(0.0),
                doc: "A voxel is valid only if the model beats zero signal at this level of an F \
                      test; 1 disables it.",
            },
        ],
        &lm::STOP,
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    axis_len("r2star_b0_lm", s, "te", 3)?;
    lm::stopping("r2star_b0_lm", p)?;
    let (lo, hi) = (p.number("r2star_min")?, p.number("r2star_max")?);
    let level = p.number("significance")?;
    if s.coils.grid.frames > MAX_E || lo.is_nan() || hi.is_nan() || lo >= hi || level > 1.0 {
        return Err(Error::Value(format!(
            "r2star_b0_lm: needs E <= {MAX_E}, significance <= 1 and r2star_min < r2star_max; got \
             E = {}, [{lo}, {hi}], {level}",
            s.coils.grid.frames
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
    let te = axis_values(s, &i, ("r2star_b0_lm", "te"), (3, 0.0))?;
    if let Some(t) = &te
        && t.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(Error::Value(format!(
            "r2star_b0_lm: te must increase; got {t:?}"
        )));
    }
    let step = te
        .as_ref()
        .map(|t| t.windows(2).fold(f64::INFINITY, |m, w| m.min(w[1] - w[0])));
    let (max_iter, gtol, xtol) = lm::stopping("r2star_b0_lm", p)?;
    let dof = (2 * g.frames - 4) as f64;
    let job = Lm {
        model: LmModel::R2StarB0,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("significance")?.powf(2.0 / dof),
    };
    let free = (f64::NEG_INFINITY, f64::INFINITY);
    let bounds = [
        free,
        free,
        (p.number("r2star_min")?, p.number("r2star_max")?),
        free,
    ];
    let (maps, limit) = out.split_at_mut(10);
    lm::solve(s, &job, &bounds, te, None, i.y.kspace()?, maps)?;
    s.fill(step.map_or(0.0, |d| 500.0 / d), &mut limit[0])?;
    done(s, rec)
}
