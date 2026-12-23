//! `despot2`: T2 from balanced SSFP images at several flip angles and a T1 map.
//!
//! On resonance `S = M0 sin a (1 - E1) / (1 - E1 E2 - (E1 - E2) cos a)`, so `S / sin a` is a
//! straight line in `S / tan a` of slope `m = (E1 - E2) / (1 - E1 E2)`.

use super::b1::{NOISE_SIGMA, SIGNIFICANCE, positive};
use super::{Despot, record_valid};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, RESIDUAL, VALID, axis_array, axis_len, axis_values, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};

const MAX_E: usize = 64;

const fn value(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Above(0.0),
        doc,
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "despot2",
    doc: "T2 of balanced SSFP magnitude images at several flip angles (DESPOT2), given the T1 \
          map and optionally B1. The images must be free of banding (on resonance, or combined \
          over phase cycles); m0 includes the decay to the echo.",
    citation: "Deoni, Rutt & Peters, Magn Reson Med 49:515 (2003)",
    tier: 3,
    signal_model: Some("bssfp"),
    coupled: &["flip_angle"],
    arrays: &[
        axis_array("flip_angle", "deg", "Nominal flip angles, in (0, 180)."),
        ArraySpec::real("t1", 2, "The T1 map, (H, W).")
            .in_unit("ms")
            .per_item(),
        ArraySpec::real("b1", 2, "Achieved over nominal flip angle, (H, W).")
            .in_unit("ratio")
            .optional()
            .per_item(),
    ],
    outputs: &[map("t2", "ms"), map("m0", "as_input"), RESIDUAL, VALID],
    params: &[&[
        positive("tr", "Repetition time of every image, ms."),
        value("t2_min", 1.0, "Smallest valid T2, ms."),
        value("t2_max", 5000.0, "Largest valid T2, ms."),
        value(
            "max_residual",
            0.15,
            "A voxel is valid only below this relative residual; 2 angles leave none.",
        ),
        NOISE_SIGMA,
        SIGNIFICANCE,
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    axis_len("despot2", s, "flip_angle", 2)?;
    let g = s.coils.grid;
    let plane = |name| {
        s.array(name)
            .map(|d| &d[d.len() - 2..] == [g.h, g.w].as_slice())
    };
    let (t1, b1) = (plane("t1"), plane("b1"));
    let ordered = p.number("t2_min")? < p.number("t2_max")?;
    if g.frames > MAX_E
        || t1 != Some(true)
        || b1 == Some(false)
        || !ordered
        || p.number("significance")? >= 1.0
    {
        return Err(Error::Value(format!(
            "despot2: needs E <= {MAX_E}, a t1 map and b1 of ({}, {}), t2_min < t2_max and \
             significance < 1; got E = {}, t1 {:?}, b1 {:?}",
            g.h,
            g.w,
            g.frames,
            s.array("t1"),
            s.array("b1")
        )));
    }
    Ok(())
}

/// `x` with `P(sum of n unit exponentials > x) = alpha`: the noise power of `n` magnitudes over
/// `2 sigma^2`.
fn tail(n: usize, alpha: f64) -> f64 {
    let above = |x: f64| {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..n {
            term *= x / k as f64;
            sum += term;
        }
        (-x).exp() * sum
    };
    let (mut lo, mut hi) = (0.0, 40.0 + 2.0 * n as f64);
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

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (frames, hw) = (i.coils.grid.frames, i.coils.grid.plane());
    let angles = axis_values(s, &i, ("despot2", "flip_angle"), (2, 0.0))?;
    if let Some(a) = &angles
        && a.iter().any(|&a| a <= 0.0 || a >= 180.0)
    {
        return Err(Error::Value(format!(
            "despot2: flip_angle must lie in (0, 180) degrees; got {a:?}"
        )));
    }
    let radians: Option<Vec<f64>> = angles.map(|a| a.iter().map(|a| a.to_radians()).collect());
    let table = s.table(frames, radians.as_deref())?;
    let sigma = p.number("noise_sigma")?;
    let job = Despot {
        h_w: hw,
        frames,
        tr: p.number("tr")?,
        t2: [p.number("t2_min")?, p.number("t2_max")?],
        limit: p.number("max_residual")?.powi(2),
        power_min: 2.0 * tail(frames, p.number("significance")?) * sigma * sigma,
    };
    let (t1, _) = i
        .real("t1")
        .ok_or_else(|| Error::Value("despot2: requires the array t1".into()))?;
    let b1 = i.real("b1").map(|b| b.0);
    let mut planes = s.vector(4 * hw)?;
    s.despot2(&job, &table, (t1, b1), i.y.kspace()?, &mut planes)?;
    s.unstack(hw, &planes, out)?;
    record_valid(s, &out[3], hw, rec)?;
    rec.done(s)
}
