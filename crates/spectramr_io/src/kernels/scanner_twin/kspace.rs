//! The k-space sums: a readout sum over x for each object row and coil, then a phase-encode sum
//! over rows. Separable does the readout sum once with the reference line's signal; direct does it
//! again for every line.

use super::{C32, Method, Object, Plan, dephased};
use crate::core::error::Result;
use crate::core::scoped_par;
use crate::kernels::GAMMA_MHZ_T;
use num_complex::Complex;
use std::f64::consts::TAU;

/// Off-resonance of cell `i` in Hz: the B0 map plus the chemical shift.
fn offset_hz(p: &Plan, o: &Object<'_>, i: usize) -> f64 {
    f64::from(o.b0_hz[i]) + f64::from(o.ppm[i]) * GAMMA_MHZ_T * p.g.field_t
}

/// Adds the readout sum of object row `y` into `out` `(coil, nx)` (split re/im).
#[allow(clippy::too_many_arguments)]
fn readout(
    p: &Plan,
    o: &Object<'_>,
    coils: &[C32],
    s: &[f32],
    line: usize,
    y: usize,
    out: &mut [C32],
) {
    let (nx, w) = (p.matrix.1, p.g.cells.1);
    let cells = p.g.cells();
    let nl = p.lines.len();
    let (mut re, mut im) = (vec![0f32; nx], vec![0f32; nx]);
    let half = (nx / 2) as f64;
    for x in 0..w {
        let i = y * w + x;
        let amp = f64::from(s[i * nl + line]);
        if amp == 0.0 {
            continue;
        }
        let t2 = f64::from(o.t2_ms[i]) * 1e-3;
        // Per sample: exp(-dwell/T2) and -2 pi (f dwell + x/FOV), as one complex step.
        let cycles = offset_hz(p, o, i) * p.dwell_s + p.position(x, nx);
        let step = Complex::from_polar((-p.dwell_s / t2).exp(), -TAU * cycles);
        let mut z = Complex::from_polar(amp * (half * p.dwell_s / t2).exp(), TAU * cycles * half);
        for n in 0..nx {
            re[n] = z.re as f32;
            im[n] = z.im as f32;
            z *= step;
        }
        if let Some(spread) = o.spread {
            let hz = [0, 1, 2].map(|a| f64::from(spread[a * cells + i]));
            // A spin echo refocuses at the echo centre, so the time counts from there.
            for n in 0..nx {
                let left = dephased(hz, (n as f64 - half) * p.dwell_s) as f32;
                re[n] *= left;
                im[n] *= left;
            }
        }
        for (c, row) in out.chunks_mut(nx).enumerate() {
            let m = coils[c * cells + i];
            for ((a, &zr), &zi) in row.iter_mut().zip(&re).zip(&im) {
                a.re += m.re * zr - m.im * zi;
                a.im += m.re * zi + m.im * zr;
            }
        }
    }
}

/// `out` `(nx,)` = the phase-encode sum of line `line` over the rows of `a` `(row, coil, nx)`.
fn encode(p: &Plan, a: &[C32], coil: usize, line: usize, out: &mut [C32]) {
    let (ny, nx) = p.matrix;
    let nc = a.len() / (p.g.cells.0 * nx);
    let m = (p.rows[line] - (ny / 2) as i64) as f64;
    let mut acc = vec![Complex::<f64>::new(0.0, 0.0); nx];
    for y in 0..p.g.cells.0 {
        let w = Complex::from_polar(1.0, -TAU * m * p.position(y, ny));
        let row = &a[(y * nc + coil) * nx..][..nx];
        for (acc, v) in acc.iter_mut().zip(row) {
            *acc += w * Complex::new(f64::from(v.re), f64::from(v.im));
        }
    }
    let scale = p.scale();
    for (o, v) in out.iter_mut().zip(&acc) {
        *o = C32::new((v.re * scale) as f32, (v.im * scale) as f32);
    }
}

/// The readout sums of every object row, `(row, coil, nx)`.
fn rows(
    p: &Plan,
    o: &Object<'_>,
    coils: &[C32],
    s: &[f32],
    line: usize,
    threads: usize,
) -> Result<Vec<C32>> {
    let unit = coils.len() / p.g.cells() * p.matrix.1;
    let mut a = vec![C32::new(0.0, 0.0); p.g.cells.0 * unit];
    scoped_par::try_for_each_run(&mut a, unit, threads, |first, run| -> Result<()> {
        for (k, out) in run.chunks_mut(unit).enumerate() {
            readout(p, o, coils, s, line, first + k, out);
        }
        Ok(())
    })?;
    Ok(a)
}

/// k-space `(coil, line, nx)`.
pub(super) fn kspace(
    p: &Plan,
    o: &Object<'_>,
    coils: &[C32],
    s: &[f32],
    method: Method,
    threads: usize,
) -> Result<Vec<C32>> {
    let nx = p.matrix.1;
    let nc = coils.len() / p.g.cells();
    let nl = p.lines.len();
    let mut out = vec![C32::new(0.0, 0.0); nc * nl * nx];
    if method == Method::Separable {
        let a = rows(p, o, coils, s, p.reference, threads)?;
        scoped_par::try_for_each_run(&mut out, nx, threads, |first, run| -> Result<()> {
            for (k, o) in run.chunks_mut(nx).enumerate() {
                let at = first + k;
                encode(p, &a, at / nl, at % nl, o);
            }
            Ok(())
        })?;
        return Ok(out);
    }
    // Direct: one line per thread, gathered as (line, coil, nx) and then reordered.
    let mut by_line = vec![C32::new(0.0, 0.0); out.len()];
    scoped_par::try_for_each_run(&mut by_line, nc * nx, threads, |first, run| -> Result<()> {
        for (k, block) in run.chunks_mut(nc * nx).enumerate() {
            let line = first + k;
            let a = rows(p, o, coils, s, line, 1)?;
            for (c, o) in block.chunks_mut(nx).enumerate() {
                encode(p, &a, c, line, o);
            }
        }
        Ok(())
    })?;
    for (at, v) in out.chunks_mut(nx).enumerate() {
        let (c, l) = (at / nl, at % nl);
        v.copy_from_slice(&by_line[(l * nc + c) * nx..][..nx]);
    }
    Ok(out)
}
