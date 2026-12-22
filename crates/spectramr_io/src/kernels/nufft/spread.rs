//! Interpolation (grid to samples, a gather) and spreading (samples to grid, a scatter) with a
//! [`Plan`]'s taps. Both read and write the grid at wrapped, data-dependent cells, so neither has
//! a SIMD variant; the `J`-long inner loops are left to the compiler.
//!
//! The gather is parallel over samples. The scatter is parallel over fixed bands of grid rows:
//! a band visits the samples whose taps reach it, by first row ascending then sample index (the
//! plan's bucket order), and writes only its own rows, so every cell sums its contributions in
//! that one order whatever the thread count or the band split.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::plan::{MAX_WIDTH, Plan};
use num_complex::Complex;

type C32 = Complex<f32>;

/// Samples per unit of the gather's parallel split.
const SAMPLE_CHUNK: usize = 4096;
/// Grid rows per band of the scatter's parallel split.
const BAND: usize = 16;

/// The wrapped indices of `J` consecutive cells from `first` on an `n` grid.
pub(super) fn cells(first: u32, n: usize, j: usize) -> [usize; MAX_WIDTH] {
    let mut out = [0usize; MAX_WIDTH];
    let mut c = first as usize;
    for o in out.iter_mut().take(j) {
        *o = c;
        c += 1;
        if c == n {
            c = 0;
        }
    }
    out
}

/// `out[s] = sum_ab w0[s,a] w1[s,b] grid[row a, col b]`, one grid `(K0, K1)`.
pub fn interp(plan: &Plan, grid: &[C32], out: &mut [C32], threads: usize) -> Result<()> {
    let (k0, k1) = plan.geo.grid;
    let j = plan.geo.window.width;
    if grid.len() != k0 * k1 || out.len() != plan.samples() {
        return Err(Error::Value(format!(
            "NUFFT interpolation: grid {} for {k0}x{k1}, output {} for {} samples",
            grid.len(),
            out.len(),
            plan.samples()
        )));
    }
    let t = threads_for(out.len() * 64 * j * j, threads);
    try_for_each_run(out, SAMPLE_CHUNK, t, |first, run| -> Result<()> {
        let at = first * SAMPLE_CHUNK;
        for (q, y) in run.iter_mut().enumerate() {
            *y = gather(plan, grid, at + q);
        }
        Ok(())
    })
}

/// Sample `s` from a `(K0, K1)` grid.
fn gather(plan: &Plan, grid: &[C32], s: usize) -> C32 {
    let (k0, k1) = plan.geo.grid;
    let j = plan.geo.window.width;
    let [r0, c0] = plan.base[s];
    let (rows, cols) = (cells(r0, k0, j), cells(c0, k1, j));
    let (wa, wb) = (&plan.w0[s * j..][..j], &plan.w1[s * j..][..j]);
    let mut acc = C32::new(0.0, 0.0);
    for (&r, &a) in rows[..j].iter().zip(wa) {
        let row = &grid[r * k1..][..k1];
        let mut part = C32::new(0.0, 0.0);
        for (&c, &b) in cols[..j].iter().zip(wb) {
            part += row[c] * b;
        }
        acc += part * a;
    }
    acc
}

/// [`interp`] at the samples `idx` only: `out[q]` is sample `idx[q]`, the same value `interp`
/// gives it.
pub fn interp_at(
    plan: &Plan,
    grid: &[C32],
    idx: &[u32],
    out: &mut [C32],
    threads: usize,
) -> Result<()> {
    let (k0, k1) = plan.geo.grid;
    let j = plan.geo.window.width;
    let m = plan.samples();
    if grid.len() != k0 * k1 || out.len() != idx.len() || idx.iter().any(|&s| s as usize >= m) {
        return Err(Error::Value(format!(
            "NUFFT interpolation: grid {} for {k0}x{k1}, {} outputs for {} indices below {m}",
            grid.len(),
            out.len(),
            idx.len()
        )));
    }
    let t = threads_for(out.len() * 64 * j * j, threads);
    try_for_each_run(out, SAMPLE_CHUNK, t, |first, run| -> Result<()> {
        let at = first * SAMPLE_CHUNK;
        for (y, &s) in run.iter_mut().zip(&idx[at..]) {
            *y = gather(plan, grid, s as usize);
        }
        Ok(())
    })
}

/// `grid[row a, col b] += w0[s,a] w1[s,b] v(s)` over every sample `s`, where `v(s)` is
/// `values[s]` (times `weights[s]` when given, conjugated when `conj`); the grid is overwritten.
pub fn spread(
    plan: &Plan,
    values: &[C32],
    weights: Option<&[f32]>,
    conj: bool,
    grid: &mut [C32],
    threads: usize,
) -> Result<()> {
    let (k0, k1) = plan.geo.grid;
    let j = plan.geo.window.width;
    let m = plan.samples();
    if grid.len() != k0 * k1 || values.len() != m || weights.is_some_and(|w| w.len() != m) {
        return Err(Error::Value(format!(
            "NUFFT spreading: grid {} for {k0}x{k1}, {} values and {:?} weights for {m} samples",
            grid.len(),
            values.len(),
            weights.map(<[f32]>::len)
        )));
    }
    let t = threads_for(grid.len() * 8 + m * 64 * j, threads);
    try_for_each_run(grid, BAND * k1, t, |first_band, run| -> Result<()> {
        run.fill(C32::new(0.0, 0.0));
        let lo = first_band * BAND;
        let hi = lo + run.len() / k1;
        // First rows whose taps reach [lo, hi), ascending: [lo - J + 1, hi) wrapped.
        let reach = j - 1;
        let ranges = if lo >= reach {
            [(lo - reach, hi), (0, 0)]
        } else {
            [(0, hi), ((k0 + lo - reach).max(hi), k0)]
        };
        for (from, to) in ranges {
            let (a, b) = (plan.row_start[from] as usize, plan.row_start[to] as usize);
            for &s in &plan.order[a..b] {
                let s = s as usize;
                let [r0, c0] = plan.base[s];
                let (rows, cols) = (cells(r0, k0, j), cells(c0, k1, j));
                let mut v = values[s];
                if conj {
                    v = v.conj();
                }
                if let Some(w) = weights {
                    v *= w[s];
                }
                let (wa, wb) = (&plan.w0[s * j..][..j], &plan.w1[s * j..][..j]);
                for (&r, &a) in rows[..j].iter().zip(wa) {
                    if r < lo || r >= hi {
                        continue;
                    }
                    let va = v * a;
                    let row = &mut run[(r - lo) * k1..][..k1];
                    for (&c, &b) in cols[..j].iter().zip(wb) {
                        row[c] += va * b;
                    }
                }
            }
        }
        Ok(())
    })
}
