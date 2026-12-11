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
use super::plan::Plan;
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

/// The DCF of `plan`'s trajectory `(k0, k1)` (the one it was built from) into `out` `(M,)`.
pub fn pipe_dcf_into(
    plan: &Plan,
    k0: &[f32],
    k1: &[f32],
    iterations: usize,
    out: &mut [f32],
) -> Result<()> {
    let m = plan.samples();
    if out.len() != m || k0.len() != m || k1.len() != m {
        return Err(Error::Value(format!(
            "NUFFT density compensation: output {}, trajectory {} and {} for {m} samples",
            out.len(),
            k0.len(),
            k1.len()
        )));
    }
    let (g0, g1) = plan.geo.grid;
    let j = plan.geo.window.width;
    let (mut t0, mut t1) = (Vec::with_capacity(m * j), Vec::with_capacity(m * j));
    for s in 0..m {
        taps(plan, 0, s, k0[s], &mut t0);
        taps(plan, 1, s, k1[s], &mut t1);
    }
    let cells = |first: u32, n: usize, t: usize| (first as usize + t) % n;
    let mut grid = vec![C32::new(0.0, 0.0); g0 * g1];
    out.fill(1.0);
    for _ in 0..iterations {
        grid.fill(C32::new(0.0, 0.0));
        for s in 0..m {
            let [r0, c0] = plan.base[s];
            for (a, ta) in t0[s * j..(s + 1) * j].iter().enumerate() {
                let row = cells(r0, g0, a) * g1;
                let va = ta.conj() * out[s];
                for (b, tb) in t1[s * j..(s + 1) * j].iter().enumerate() {
                    grid[row + cells(c0, g1, b)] += va * tb.conj();
                }
            }
        }
        for s in 0..m {
            let [r0, c0] = plan.base[s];
            let mut acc = C32::new(0.0, 0.0);
            for (a, ta) in t0[s * j..(s + 1) * j].iter().enumerate() {
                let row = cells(r0, g0, a) * g1;
                let mut part = C32::new(0.0, 0.0);
                for (b, tb) in t1[s * j..(s + 1) * j].iter().enumerate() {
                    part += grid[row + cells(c0, g1, b)] * tb;
                }
                acc += part * ta;
            }
            out[s] /= crate::kernels::math::exact::cabs(acc);
        }
    }
    Ok(())
}
