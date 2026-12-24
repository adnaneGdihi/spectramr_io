//! `t1_vfa_lm`: the spoiled gradient echo fitted in the signal, from the DESPOT1 line.

use super::t1_vfa::{ARRAYS, SEQUENCE, shapes, solve};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "t1_vfa_lm",
    needs_phase: PhaseNeed::None,
    doc: "T1 of magnitude images at several flip angles by Levenberg-Marquardt on the signal \
          S = M0 sin a (1 - E1) / (1 - E1 cos a), started from the DESPOT1 line, with an optional \
          B1 map.",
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
        lm::var("t1_var", "ms^2"),
        lm::var("m0_var", "as_input^2"),
        lm::var("r1_var", "1/ms^2"),
    ],
    params: &[&SEQUENCE, &[lm::FLOOR, lm::VARIANCE], &lm::STOP],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lm::stopping("t1_vfa_lm", p)?;
    shapes("t1_vfa_lm", s, p)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (max_iter, gtol, xtol) = lm::stopping("t1_vfa_lm", p)?;
    let stop = ("t1_vfa_lm", max_iter, gtol, xtol);
    solve(s, &i, p, stop, p.flag("variance")?, (out, rec))
}
