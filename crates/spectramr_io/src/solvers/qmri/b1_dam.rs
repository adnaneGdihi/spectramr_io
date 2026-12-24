//! `b1_dam`: the double-angle method, images at nominal `a` and `2a` with a repetition time long
//! enough for full recovery: `alpha = arccos(s2 / (2 s1))`, `b1 = alpha / a`.

use super::Ops;
use super::b1::{B1, FLIP_ANGLE, NOISE_SIGMA, SIGNIFICANCE, check, solve};
use crate::core::error::Result;
use crate::solvers::check::Shape;
use crate::solvers::meta::{PhaseNeed, SolverMeta};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "b1_dam",
    needs_phase: PhaseNeed::Sign,
    doc: "Transmit field by the double-angle method: image 0 at the nominal flip angle a, image \
          1 at 2a, TR >> T1; alpha = arccos(s2 / (2 s1)) in [0, 90] degrees, b1 = alpha / a. \
          An angle past 90 degrees turns the sign of s2, which valid refuses; magnitudes hide it: \
          180 - alpha comes back valid, so they will do only where no angle reaches 90 degrees. \
          valid needs s2 <= 2 s1 and s1 above noise_sigma's noise.",
    citation: "Stollberger and Wach, Magn Reson Med 35:246 (1996)",
    params: &[&[FLIP_ANGLE, NOISE_SIGMA, SIGNIFICANCE]],
    refuse,
    ..B1
};

/// The second image is at `2a`, so `a` is 90 degrees at most.
fn refuse(s: &Shape, p: &Params) -> Result<()> {
    check(META.name, s, p, 90.0)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, i, p, 0.0, out, rec)
}
