//! [`Ops::amplification`](super::calib::Ops::amplification) on the host, one pixel per task.

use super::calib::{Calib, Systems, probe};
use super::noise::GRID;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::linalg::C64;
use crate::solvers::space::C32;
use std::f64::consts::TAU;

/// The share of the largest pixel power below which a pixel is not object.
pub const OBJECT: f64 = 0.05;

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
    let turn = |k: isize, m: isize, n: usize| (k * m).rem_euclid(n as isize) as f64 / n as f64;
    let wide = |z: C32| C64::new(z.re.into(), z.im.into());
    let mut found = vec![(0.0f64, 0.0f64); nh * nw];
    let tasks: Vec<_> = found.iter_mut().enumerate().collect();
    let work = nh * nw * coils * (height * width + sys.sources.len());
    try_for_each_owned(tasks, threads_for(work, threads), |(q, pixel)| {
        let mh = (q / nw) as isize - (nh / 2) as isize;
        let mw = (q % nw) as isize - (nw / 2) as isize;
        let p: Vec<C64> = (0..coils)
            .map(|k| {
                let plane = &data[k * h * w..(k + 1) * h * w];
                (0..height * width)
                    .map(|e| {
                        let (i, j) = (top + e / width, left + e % width);
                        let a = turn(i as isize - (h / 2) as isize, mh, nh)
                            + turn(j as isize - (w / 2) as isize, mw, nw);
                        wide(plane[i * w + j]) * C64::from_polar(1.0, TAU * a)
                    })
                    .sum()
            })
            .collect();
        // v = (I + W^T e^(-i d r)) conj(p): sampled points pass, missing ones are interpolated.
        let mut v: Vec<C64> = p.iter().map(C64::conj).collect();
        for s in 0..sys.count() {
            let (from, n) = (sys.start[s] as usize, sys.size(s));
            for (j, &column) in sys.sources[from..from + n].iter().enumerate() {
                let (tap, source) = (column as usize / coils, column as usize % coils);
                let dh = (tap / ww) as isize - (wh / 2) as isize;
                let dw = (tap % ww) as isize - (ww / 2) as isize;
                let shift = C64::from_polar(1.0, -TAU * (turn(dh, mh, nh) + turn(dw, mw, nw)));
                let sum: C64 = (0..coils)
                    .map(|t| wide(weights[from * coils + t * n + j]) * p[t].conj())
                    .sum();
                v[source] += sum * shift;
            }
        }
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
