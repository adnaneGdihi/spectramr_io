//! `tofts_lm`: the extended Tofts convolution fitted directly, from the linear form.

use super::tofts_linear::{ARRAYS, SEQUENCE, frames, solve};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "tofts_lm",
    needs_phase: PhaseNeed::Sign,
    doc: "Ktrans, ve and vp of a concentration series by Levenberg-Marquardt on C = Ktrans \
          (Cp * exp(-kep t)) + vp Cp, trapezoid rule with its end points, started from \
          tofts_linear. Ktrans in [0, 0.1] 1/s, ve in [0.001, 1].",
    citation: "Tofts et al., J Magn Reson Imaging 10:223 (1999)",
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
        lm::var("ktrans_var", "(1/s)^2"),
        lm::var("ve_var", "ratio^2"),
        lm::var("vp_var", "ratio^2"),
        lm::var("kep_var", "(1/s)^2"),
    ],
    params: &[&SEQUENCE, &[lm::VARIANCE], &lm::STOP],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lm::stopping("tofts_lm", p)?;
    frames("tofts_lm", s, 4, MAX_ROWS)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (max_iter, gtol, xtol) = lm::stopping("tofts_lm", p)?;
    let stop = ("tofts_lm", max_iter, gtol, xtol);
    solve(s, &i, p, stop, p.flag("variance")?, (out, rec))
}
