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
    needs_phase: PhaseNeed::Complex,
    doc: "s(TE) = c exp((-R2* + i 2 pi f) TE) of complex echoes (no bipolar phase term) by \
          Levenberg-Marquardt. Start: f from the phase steps of the closest echoes (unambiguous \
          below alias_limit), R2* log-linear, c by least squares. Unequal spacings are refitted \
          from the aliases f +- k / step.",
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
        lm::REASON,
        lm::ITERATIONS,
        lm::var("r2star_var", "1/ms^2"),
        lm::var("b0_var", "Hz^2"),
        lm::var("s0_var", "as_input^2"),
        lm::var("phase0_var", "rad^2"),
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
                doc: "A bound on the share of pure-noise voxels that are valid: |r|^2 / |y|^2 \
                      must lie below this level of its null law Beta(E - 2, 2), divided by the \
                      starts searched; 1 disables it.",
            },
            lm::FLOOR,
            lm::VARIANCE,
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

/// Shifts of `f` to refit from, cycles/ms, and the period of `f` (0 if none is needed): the echo
/// times have the period `1 / g`, `g` the common measure of their gaps, and the closest echoes
/// `1 / step`.
fn aliases(t: &[f64], step: f64) -> (f64, Vec<f64>) {
    let tol = 1e-3 * step;
    let mut g = step;
    for &te in &t[1..] {
        let (mut a, mut b) = (te - t[0], g);
        while b > tol {
            (a, b) = (b, a - b * (a / b).floor());
            // A remainder within rounding of the divisor is no remainder.
            if a - b <= tol {
                b = 0.0;
            }
        }
        g = a;
    }
    // Below this the set has no period that matters: search three shifts each way.
    let common = g > step / 64.0;
    let n = if common {
        (step / g).round() as usize
    } else {
        2 * MAX_ALIAS
    };
    let mut shifts = Vec::new();
    for k in 1..=(n / 2).min(MAX_ALIAS / 2) {
        shifts.push(k as f64 / step);
        if 2 * k != n {
            shifts.push(-(k as f64) / step);
        }
    }
    let period = if common && n > 1 { 1.0 / g } else { 0.0 };
    (period, shifts)
}

/// `x` with `P(X <= x) = level` for `X ~ Beta(a, 2)`, whose law is `(a + 1) x^a - a x^(a + 1)`.
fn beta_quantile(a: f64, level: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..100 {
        let x = 0.5 * (lo + hi);
        match x.powf(a) * (a + 1.0 - a * x) < level {
            true => lo = x,
            false => hi = x,
        }
    }
    lo
}

/// What the echo times give the search; absent while measuring.
struct Echoes {
    t: Vec<f64>,
    /// The closest pair.
    step: f64,
    period: f64,
    shifts: Vec<f64>,
}

impl Echoes {
    fn new(t: Vec<f64>) -> Self {
        let step = t.windows(2).fold(f64::INFINITY, |m, w| m.min(w[1] - w[0]));
        let (period, shifts) = aliases(&t, step);
        Echoes {
            t,
            step,
            period,
            shifts,
        }
    }

    /// Independent frequencies the start and the aliases cover, twice for R2*.
    fn starts(&self) -> f64 {
        let span = self.t[self.t.len() - 1] - self.t[0];
        2.0 * ((span / self.step).round() + 1.0) * (1 + self.shifts.len()) as f64
    }

    /// The constants of [`LmModel::R2StarB0`].
    fn constants(&self) -> Vec<f64> {
        let mut c = self.t.clone();
        c.extend([self.period, self.shifts.len() as f64]);
        c.extend(&self.shifts);
        c.resize(self.t.len() + 2 + MAX_ALIAS, 0.0);
        c
    }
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
    let echoes = te.map(Echoes::new);
    let starts = echoes.as_ref().map_or(1.0, Echoes::starts);
    let level = p.number("significance")?;
    let limit = match level < 1.0 {
        true => beta_quantile((g.frames - 2) as f64, level / starts),
        false => 1.0,
    };
    let (max_iter, gtol, xtol) = lm::stopping("r2star_b0_lm", p)?;
    let job = Lm {
        model: LmModel::R2StarB0,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit,
        floor: p.number("eps")?,
        variance: p.flag("variance")?,
    };
    let free = (f64::NEG_INFINITY, f64::INFINITY);
    let bounds = [
        free,
        free,
        (p.number("r2star_min")?, p.number("r2star_max")?),
        free,
    ];
    let consts = echoes.as_ref().map(Echoes::constants);
    let (maps, limit) = out.split_at_mut(out.len() - 1);
    lm::solve(
        s,
        &job,
        &bounds,
        consts,
        (None, i.y.kspace()?),
        (g, maps),
        rec,
    )?;
    s.fill(echoes.map_or(0.0, |e| 500.0 / e.step), &mut limit[0])
}
