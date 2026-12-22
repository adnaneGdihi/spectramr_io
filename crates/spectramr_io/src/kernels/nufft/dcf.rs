//! Pipe-Menon density compensation on a [`Plan`]: from `w = 1`, `iterations` times
//! `w_j /= |sum_c T_j(c) sum_j' w_j' conj(T_j'(c))|` over the grid cells `c` (no DFT), with
//! `T_j(c) = psi(d) exp(i pi s d / K)` per axis, `d = u_j - l` the sample's distance to the cell
//! before wrapping and `s` = 1 on an even image side, 0 on an odd one. `torchkbnufft`'s tables carry
//! that phase and its `calc_density_compensation_function` keeps it (inferred from its behaviour:
//! the source was not read), so this reproduces the owners' DCF; on odd sides it is the plain
//! real-kernel iteration. Serial (runs once per trajectory, cached by its callers), so the bytes
//! do not depend on the thread count; scattered access, no SIMD. Peak memory: the grid
//! `8 K0 K1` bytes and `8 M (J0 + J1 + 2)` bytes of complex taps and sums.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_owned;
use super::plan::Plan;
use super::spread::cells;
use num_complex::Complex;
use std::f64::consts::{PI, TAU};

type C32 = Complex<f32>;

/// The complex taps of one coordinate on axis `a`: `w_t exp(i phi (u - first - t))`.
fn taps(plan: &Plan, a: usize, s: usize, k: f32, out: &mut Vec<C32>) {
    let (big_k, n) = if a == 0 {
        (plan.geo.grid.0, plan.geo.image.0)
    } else {
        (plan.geo.grid.1, plan.geo.image.1)
    };
    let j = plan.geo.window.width;
    let phi = if n.is_multiple_of(2) {
        PI / big_k as f64
    } else {
        0.0
    };
    let u = f64::from(k) * big_k as f64 / TAU;
    let first = (u - j as f64 / 2.0).floor() + 1.0;
    let w = if a == 0 { &plan.w0 } else { &plan.w1 };
    for (t, &wt) in w[s * j..(s + 1) * j].iter().enumerate() {
        let p = phi * (u - first - t as f64);
        out.push(C32::new(wt * p.cos() as f32, wt * p.sin() as f32));
    }
}

/// The taps of every sample on both axes, `J` per sample.
struct Taps {
    t0: Vec<C32>,
    t1: Vec<C32>,
}

impl Taps {
    fn new(plan: &Plan, k0: &[f32], k1: &[f32]) -> Self {
        let m = plan.samples();
        let j = plan.geo.window.width;
        let (mut t0, mut t1) = (Vec::with_capacity(m * j), Vec::with_capacity(m * j));
        for s in 0..m {
            taps(plan, 0, s, k0[s], &mut t0);
            taps(plan, 1, s, k1[s], &mut t1);
        }
        Taps { t0, t1 }
    }
}

/// The fixed point on the first `out.len()` samples of `plan` (`out` starts at 1).
fn solve(plan: &Plan, tp: &Taps, iterations: usize, out: &mut [f32]) {
    let (g0, g1) = plan.geo.grid;
    let j = plan.geo.window.width;
    let mut grid = vec![C32::new(0.0, 0.0); g0 * g1];
    out.fill(1.0);
    for _ in 0..iterations {
        grid.fill(C32::new(0.0, 0.0));
        for s in 0..out.len() {
            let [r0, c0] = plan.base[s];
            let (rows, cols) = (cells(r0, g0, j), cells(c0, g1, j));
            for (a, ta) in tp.t0[s * j..(s + 1) * j].iter().enumerate() {
                let row = rows[a] * g1;
                let va = ta.conj() * out[s];
                for (b, tb) in tp.t1[s * j..(s + 1) * j].iter().enumerate() {
                    grid[row + cols[b]] += va * tb.conj();
                }
            }
        }
        for s in 0..out.len() {
            let [r0, c0] = plan.base[s];
            let (rows, cols) = (cells(r0, g0, j), cells(c0, g1, j));
            let mut acc = C32::new(0.0, 0.0);
            for (a, ta) in tp.t0[s * j..(s + 1) * j].iter().enumerate() {
                let row = rows[a] * g1;
                let mut part = C32::new(0.0, 0.0);
                for (b, tb) in tp.t1[s * j..(s + 1) * j].iter().enumerate() {
                    part += grid[row + cols[b]] * tb;
                }
                acc += part * ta;
            }
            out[s] /= crate::kernels::math::exact::cabs(acc);
        }
    }
}

fn check(plan: &Plan, k0: &[f32], k1: &[f32], out: usize, want: usize) -> Result<()> {
    let m = plan.samples();
    if out != want || k0.len() != m || k1.len() != m {
        return Err(Error::Value(format!(
            "NUFFT density compensation: output {out} (expected {want}), trajectory {} and {} for {m} samples",
            k0.len(),
            k1.len()
        )));
    }
    Ok(())
}

/// The DCF of `plan`'s trajectory `(k0, k1)` (the one it was built from) into `out` `(M,)`.
pub fn pipe_dcf_into(
    plan: &Plan,
    k0: &[f32],
    k1: &[f32],
    iterations: usize,
    out: &mut [f32],
) -> Result<()> {
    check(plan, k0, k1, out.len(), plan.samples())?;
    solve(plan, &Taps::new(plan, k0, k1), iterations, out);
    Ok(())
}

/// What [`pipe_dcf_prefixes_into`] solves: the prefix lengths and the solver's knobs.
pub struct Prefixes<'a> {
    pub lens: &'a [usize],
    pub iterations: usize,
    pub normalise: bool,
    pub threads: usize,
}

/// The DCF of each prefix `[..lens[t]]` of `plan`'s trajectory, solved on that prefix alone, into
/// `out` `(T, M)` (zero past `lens[t]`). `normalise` divides each row by its mean over the
/// prefix (float64 sum, floored at 1e-12). Rungs run on `threads` threads, each serial, so the
/// bytes do not depend on `threads`; the taps are built once for all of them.
pub fn pipe_dcf_prefixes_into(
    plan: &Plan,
    k0: &[f32],
    k1: &[f32],
    p: &Prefixes<'_>,
    out: &mut [f32],
) -> Result<()> {
    let m = plan.samples();
    let (lens, iterations, normalise) = (p.lens, p.iterations, p.normalise);
    check(plan, k0, k1, out.len(), lens.len() * m)?;
    if let Some(&l) = lens.iter().find(|&&l| l == 0 || l > m) {
        return Err(Error::Value(format!(
            "NUFFT density compensation: prefix length {l} outside 1..={m}"
        )));
    }
    let tp = Taps::new(plan, k0, k1);
    let rows: Vec<(usize, &mut [f32])> = lens.iter().copied().zip(out.chunks_mut(m)).collect();
    try_for_each_owned::<_, Error>(rows, p.threads, |(len, row)| {
        row.fill(0.0);
        solve(plan, &tp, iterations, &mut row[..len]);
        if normalise {
            let sum: f64 = row[..len].iter().map(|&v| f64::from(v)).sum();
            let mean = (sum / len as f64).max(1e-12);
            row[..len]
                .iter_mut()
                .for_each(|v| *v = (f64::from(*v) / mean) as f32);
        }
        Ok(())
    })
}
