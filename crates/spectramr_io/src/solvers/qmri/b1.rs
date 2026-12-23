//! What `b1_dam` and `b1_afi` share: the row, the checks and the solve.
//!
//! `valid` needs the arc cosine's argument in range, the first image above noise (a magnitude of
//! pure complex Gaussian noise exceeds `k sigma` with probability `exp(-k^2 / 2)`, so
//! `s1^2 > k^2 sigma^2`, `k^2 = 2 ln(1 / significance)`) and, for complex images, not
//! `Re(conj(s1) s2) < -k sigma sqrt(|s1|^2 + |s2|^2)`: a flipped second image is past the branch.

use super::{Angle, Ops};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::record_valid;
use crate::solvers::fit::{FIT, VALID, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const FLIP_ANGLE: ParamSpec = positive("flip_angle", "The nominal flip angle, degrees.");
pub(super) const NOISE_SIGMA: ParamSpec = positive(
    "noise_sigma",
    "Noise standard deviation of each real channel of the images, in their unit.",
);
pub(super) const SIGNIFICANCE: ParamSpec = ParamSpec {
    name: "significance",
    ty: Ty::Number,
    default: Default::Number(0.005),
    must: Must::Above(0.0),
    doc: "The chance that a voxel of pure noise passes the noise test of valid.",
};

/// A number the call must give, above 0.
pub(super) const fn positive(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc,
    }
}

/// What the two rows share.
pub(super) const B1: SolverMeta = SolverMeta {
    tier: 2,
    coupled: &["flip_angle"],
    outputs: &[map("b1", "ratio"), map("flip_angle", "deg"), VALID],
    ..FIT
};

/// Two images, one coil, a significance level below 1 and the nominal angle below `most`.
pub(super) fn check(method: &str, s: &Shape, p: &Params, most: f64) -> Result<()> {
    let (frames, coils) = (s.coils.grid.frames, s.coils.coils);
    let (angle, alpha) = (p.number("flip_angle")?, p.number("significance")?);
    if frames != 2 || coils != 1 || angle > most || alpha >= 1.0 {
        return Err(Error::Value(format!(
            "{method}: needs an image series (..., 2, H, W), flip_angle <= {most} degrees and \
             significance < 1; got {frames} images, {coils} coil(s), flip_angle {angle}, \
             significance {alpha}"
        )));
    }
    Ok(())
}

/// Solves with `TR2 / TR1 = ratio`, 0 for the double angle.
pub(super) fn solve<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    ratio: f64,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let hw = i.coils.grid.plane();
    let sigma = p.number("noise_sigma")?;
    let job = Angle {
        h_w: hw,
        ratio,
        nominal: p.number("flip_angle")?,
        power_min: 2.0 * (1.0 / p.number("significance")?).ln() * sigma * sigma,
    };
    let mut planes = s.vector(3 * hw)?;
    s.flip_angle(&job, i.y.kspace()?, &mut planes)?;
    s.unstack(hw, &planes, out)?;
    record_valid(s, &out[2], hw, rec)?;
    rec.done(s)
}

/// `x` with `P(sum of n unit exponentials > x) = alpha`: the noise power of `n` magnitudes over
/// `2 sigma^2`.
pub(super) fn tail(n: usize, alpha: f64) -> f64 {
    let above = |x: f64| {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..n {
            term *= x / k as f64;
            sum += term;
        }
        (-x).exp() * sum
    };
    // `exp(-x)` is 0 past 745, so the bracket holds the root of any significance.
    let (mut lo, mut hi) = (0.0, 800.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if above(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_noise_tail_is_reached_at_any_significance() {
        for (n, alpha) in [(2, 0.005), (5, 1e-9), (5, 1e-30), (64, 1e-200)] {
            let x = super::tail(n, alpha);
            let (mut term, mut sum) = (1.0, 1.0);
            for k in 1..n {
                term *= x / k as f64;
                sum += term;
            }
            let got = (-x).exp() * sum;
            assert!(
                (got / alpha - 1.0).abs() < 1e-9,
                "n {n} alpha {alpha}: {got}"
            );
        }
    }
}
