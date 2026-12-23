//! [`Ops::amplification`](super::calib::Ops::amplification) on the host, one pixel per task.

use super::calib::{Calib, Systems, probe};
use super::noise::GRID;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::C32;
use std::f64::consts::TAU;

/// The share of the largest pixel power below which a pixel is not object.
pub const OBJECT: f64 = 0.05;

/// `exp(i 2 pi k / n)` for `k < n`; the index of every phase is an integer.
pub(super) fn roots(n: usize) -> Vec<C64> {
    (0..n)
        .map(|k| C64::from_polar(1.0, TAU * k as f64 / n as f64))
        .collect()
}

fn turn(e: &[C64], k: isize, m: isize) -> C64 {
    e[(k * m).rem_euclid(e.len() as isize) as usize]
}

/// The offset of index `k` from the centre of an axis of `n`.
pub(super) fn from_centre(k: usize, n: usize) -> isize {
    k as isize - (n / 2) as isize
}

/// `v = (I + W^T e^(-i d r)) q` at pixel `(mh, mw)`, `q = conj(p)` of the coil combination `p`:
/// what the lattice kernels make of the zero-filled coil images, the phase once per tap.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn combined(
    sys: &Systems,
    weights: &[C32],
    (wh, ww): (usize, usize),
    (eh, ew): (&[C64], &[C64]),
    (mh, mw): (isize, isize),
    q: &[C64],
    sums: &mut Vec<C64>,
    v: &mut Vec<C64>,
) {
    let coils = q.len();
    let shifts: Vec<C64> = (0..wh * ww)
        .map(|tap| {
            let (dh, dw) = (from_centre(tap / ww, wh), from_centre(tap % ww, ww));
            (turn(eh, dh, mh) * turn(ew, dw, mw)).conj()
        })
        .collect();
    v.clear();
    v.extend_from_slice(q);
    for s in 0..sys.count() {
        let (from, n) = (sys.start[s] as usize, sys.size(s));
        sums.clear();
        sums.resize(n, C64::default());
        for (row, q) in weights[from * coils..][..coils * n].chunks(n.max(1)).zip(q) {
            for (sum, &w) in sums.iter_mut().zip(row) {
                let (a, b) = (f64::from(w.re), f64::from(w.im));
                sum.re += a * q.re - b * q.im;
                sum.im += a * q.im + b * q.re;
            }
        }
        for (sum, &column) in sums.iter().zip(&sys.sources[from..from + n]) {
            v[column as usize % coils] += sum * shifts[column as usize / coils];
        }
    }
}

/// The 95th percentile of g over the object; `data` starts with the item's coil planes.
pub fn percentile(
    c: &Calib,
    sys: &Systems,
    data: &[C32],
    weights: &[C32],
    threads: usize,
) -> Result<Option<f64>> {
    let ((h, w), (wh, ww), coils) = (c.plane, c.window, c.coils);
    let ((nh, nw), (top, left, height, width)) = probe(c, GRID);
    let (eh, ew) = (roots(nh), roots(nw));
    let wide = |z: C32| C64::new(z.re.into(), z.im.into());
    // The coil images of the block, the DFT along its rows first: `(coils, height, nw)`.
    let mut half = vec![C64::default(); coils * height * nw];
    let row_threads = threads_for(16 * half.len() * width, threads);
    try_for_each_run(&mut half, nw, row_threads, |first, run| {
        for (e, out) in run.chunks_mut(nw).enumerate() {
            let (k, i) = ((first + e) / height, (first + e) % height);
            let row = &data[(k * h + top + i) * w + left..][..width];
            for (q, v) in out.iter_mut().enumerate() {
                let mw = from_centre(q, nw);
                *v = (row.iter().enumerate())
                    .map(|(j, &z)| wide(z) * turn(&ew, from_centre(left + j, w), mw))
                    .sum();
            }
        }
        Ok::<(), Error>(())
    })?;
    let mut found = vec![(0.0f64, 0.0f64); nh * nw];
    let tasks: Vec<_> = found.iter_mut().enumerate().collect();
    let work = nh * nw * coils * (height + sys.sources.len());
    try_for_each_owned(tasks, threads_for(work, threads), |(q, pixel)| {
        let (mh, mw) = (from_centre(q / nw, nh), from_centre(q % nw, nw));
        let p: Vec<C64> = (0..coils)
            .map(|k| {
                (0..height)
                    .map(|i| {
                        half[(k * height + i) * nw + q % nw]
                            * turn(&eh, from_centre(top + i, h), mh)
                    })
                    .sum()
            })
            .collect();
        let q: Vec<C64> = p.iter().map(C64::conj).collect();
        let (mut sums, mut v) = (Vec::new(), Vec::new());
        combined(
            sys,
            weights,
            (wh, ww),
            (&eh, &ew),
            (mh, mw),
            &q,
            &mut sums,
            &mut v,
        );
        let power: f64 = p.iter().map(C64::norm_sqr).sum();
        let out: f64 = v.iter().map(C64::norm_sqr).sum();
        // The zero-filled noise has 1 / R of the variance, and g compares against R times the
        // full one.
        let r = (sys.count() + 1) as f64;
        *pixel = (out / power / (r * r), power);
        Ok::<(), Error>(())
    })?;
    let top = found.iter().fold(0.0, |m: f64, v| m.max(v.1));
    let mut g: Vec<f64> = (found.iter())
        .filter(|v| v.1 > 0.0 && v.1 >= OBJECT * top)
        .map(|v| v.0)
        .collect();
    if g.is_empty() || g.iter().any(|v| v.is_nan()) {
        return Ok(None);
    }
    g.sort_unstable_by(f64::total_cmp);
    Ok(Some(g[g.len() * 95 / 100].sqrt()))
}
