//! `ivim_lm`: the bi-exponential fitted to all b-values at once, from the segmented fit.

use super::ivim_segmented::{ARRAYS, SEQUENCE, shapes, solve};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "ivim_lm",
    needs_phase: PhaseNeed::None,
    doc: "Intravoxel incoherent motion by Levenberg-Marquardt on S0, f, d and d* together, \
          started from ivim_segmented.",
    citation: "Le Bihan et al., Radiology 168:497 (1988)",
    workflows: &[Workflow::DiffusionWeighted],
    signal_model: Some("ivim"),
    coupled: &["diffusion_encoding"],
    arrays: ARRAYS,
    outputs: &[
        map("f", "ratio"),
        map("d", "mm^2/s"),
        map("d_star", "mm^2/s"),
        map("s0", "as_input"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        lm::var("f_var", "ratio^2"),
        lm::var("d_var", "(mm^2/s)^2"),
        lm::var("d_star_var", "(mm^2/s)^2"),
        lm::var("s0_var", "as_input^2"),
    ],
    params: &[&SEQUENCE, &[lm::FLOOR, lm::VARIANCE], &lm::STOP],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lm::stopping("ivim_lm", p)?;
    shapes("ivim_lm", s, p)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (max_iter, gtol, xtol) = lm::stopping("ivim_lm", p)?;
    let stop = ("ivim_lm", max_iter, gtol, xtol);
    solve(s, &i, p, stop, p.flag("variance")?, (out, rec))
}
