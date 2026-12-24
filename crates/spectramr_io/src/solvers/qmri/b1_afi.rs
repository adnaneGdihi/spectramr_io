//! `b1_afi`: actual flip angle imaging, a spoiled steady state with two alternating repetition
//! times much shorter than T1: with `r = s2 / s1` and `n = TR2 / TR1`,
//! `alpha = arccos((r n - 1) / (n - r))`.

use super::Ops;
use super::b1::{B1, FLIP_ANGLE, NOISE_SIGMA, SIGNIFICANCE, check, positive, solve};
use crate::core::error::{Error, Result};
use crate::solvers::check::Shape;
use crate::solvers::meta::{PhaseNeed, SolverMeta};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{ParamSpec, Params};

const TR1: ParamSpec = positive("tr1", "Repetition time before image 0 is refreshed, ms.");
const TR2: ParamSpec = positive("tr2", "The longer repetition time of image 1, ms.");

pub static META: SolverMeta = SolverMeta {
    name: "b1_afi",
    needs_phase: PhaseNeed::Sign,
    doc: "Transmit field by actual flip angle imaging: images of TR1 and TR2 > TR1, TR << T1; \
          alpha = arccos((r n - 1) / (n - r)), r = s2 / s1, n = TR2 / TR1, b1 = alpha / a. \
          An angle past arccos(-1/n) turns the sign of s2, which valid refuses; magnitudes hide \
          it and a smaller angle comes back valid, so they will do only where no angle reaches \
          arccos(-1/n). valid needs r <= 1 and s1 above noise_sigma's noise.",
    citation: "Yarnykh, Magn Reson Med 57:192 (2007)",
    params: &[&[FLIP_ANGLE, TR1, TR2, NOISE_SIGMA, SIGNIFICANCE]],
    refuse,
    ..B1
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (tr1, tr2) = (p.number("tr1")?, p.number("tr2")?);
    if tr2 <= tr1 {
        return Err(Error::Value(format!(
            "b1_afi: needs tr2 > tr1; got tr1 {tr1}, tr2 {tr2}"
        )));
    }
    // Past `arccos(-1 / n)` the second image is negative and its magnitude folds back.
    check(META.name, s, p, (-tr1 / tr2).acos().to_degrees())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let ratio = p.number("tr2")? / p.number("tr1")?;
    solve(s, i, p, ratio, out, rec)
}
