//! `bssfp_oracle`: T1, T2, M0 and off-resonance of phase-cycled balanced SSFP from the Fourier
//! modes -1, 0 and 1 of the signal over the phase cycle (Plaehn).
//!
//! `1 / (1 - b cos y)` is a geometric series in `z = r e^{i 2 pi f TR}`, `b = 2 r / (1 + r^2)`, so
//! the modes `>= 0` are `A' z^k` and those `< 0` are `B' conj(z)^{-k-1}`. `N` samples add the modes
//! `N` apart, which are the same two series and are summed; `z` is then a fixed point.

use super::bssfp::{self, BSSFP, Solver};
use super::cpu_bssfp::{Found, Samples};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::meta::{PhaseNeed, SolverMeta};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

const NAME: &str = "bssfp_oracle";
const LEAST: usize = 4;
/// Of the fixed point; 761 is the most seen, with 4 images.
pub(super) const STEPS: usize = 1500;

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "T1, T2, M0 and off-resonance of phase-cycled balanced SSFP images, coil-combined and \
          complex, at 4 or more RF phase increments evenly over 360 degrees: a closed form of \
          three Fourier modes over the cycle, with the aliasing of few images removed by a fixed \
          point. Holds at any flip angle and echo time, for one tissue per voxel. b0 is known up to \
          1 / TR.",
    citation: "Plaehn et al., Magn Reson Med 93:1657 (2025)",
    refuse,
    ..BSSFP
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    bssfp::check(NAME, LEAST, s, p)
}

fn cycles(degrees: &[f64]) -> Result<()> {
    let n = degrees.len();
    let mut slots = vec![false; n];
    for d in degrees {
        let at = (d - degrees[0]).rem_euclid(360.0) * n as f64 / 360.0;
        if (at - at.round()).abs() < 1e-3 {
            slots[at.round() as usize % n] = true;
        }
    }
    if slots.contains(&false) {
        return Err(Error::Value(format!(
            "{NAME}: needs phase increments evenly over 360 degrees, each once; got {degrees:?}"
        )));
    }
    Ok(())
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    bssfp::run(s, i, p, (NAME, Solver::Modes, cycles), out, rec)
}

type C = [f64; 2];

#[inline(always)]
fn mul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline(always)]
fn conj(a: C) -> C {
    [a[0], -a[1]]
}

#[inline(always)]
fn size2(a: C) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

/// `a / b`.
#[inline(always)]
fn over(a: C, b: C) -> C {
    let k = 1.0 / size2(b);
    let z = mul(a, conj(b));
    [z[0] * k, z[1] * k]
}

/// `z^{n-2}`, `z^{n-1}`.
#[inline(always)]
fn powers(z: C, n: usize) -> (C, C) {
    let (mut p, mut k) = ([1.0, 0.0], 0);
    while k < n - 2 {
        p = mul(p, z);
        k += 1;
    }
    (p, mul(p, z))
}

/// `E2`, `b` and the phase from the three modes; NaN when the fixed point is not reached.
#[inline(always)]
pub(super) fn find(s: &Samples) -> Found {
    let n = s.re.len();
    // (1/N) sum_n y_n e^{i k p_n} for k = -1, 0, 1.
    let (mut low, mut zero, mut one) = ([0.0; 2], [0.0; 2], [0.0; 2]);
    for k in 0..n {
        let (x, y, c, d) = (s.re[k], s.im[k], s.cos[k], s.sin[k]);
        let (xc, xd, yc, yd) = (x * c, x * d, y * c, y * d);
        zero = [zero[0] + x, zero[1] + y];
        one = [one[0] + (xc - yd), one[1] + (xd + yc)];
        low = [low[0] + (xc + yd), low[1] + (yc - xd)];
    }
    let (first, last) = (over(one, zero), over(low, zero));
    let mut z = first;
    let mut reached = false;
    for _ in 0..STEPS {
        let (p, q) = powers(z, n);
        let k = (1.0 - size2(z)) / (1.0 - size2(q));
        let t = mul([(last[0] - q[0]) * k, (last[1] - q[1]) * k], conj(p));
        let next = [first[0] - t[0], first[1] - t[1]];
        let step = size2([next[0] - z[0], next[1] - z[1]]);
        z = next;
        if step < 1e-28 {
            reached = true;
            break;
        }
    }
    let (_, q) = powers(z, n);
    let qz = mul(q, z);
    let shared = mul(low, conj(q));
    let back = mul(zero, q);
    let up = mul(
        [zero[0] - shared[0], zero[1] - shared[1]],
        [1.0 - qz[0], -qz[1]],
    );
    let down = mul([low[0] - back[0], low[1] - back[1]], [1.0 - qz[0], qz[1]]);
    let r = if reached { size2(z).sqrt() } else { f64::NAN };
    let x = (size2(down) / size2(up)).sqrt();
    let a = (r + x) / (1.0 + x * r);
    (a, 2.0 * r / (1.0 + r * r), [z[0] / r, z[1] / r])
}
