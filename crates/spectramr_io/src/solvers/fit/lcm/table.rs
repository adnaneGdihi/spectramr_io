//! The table of an [`Lcm`]: the unit basis, the splines and the start's linear fits, on the host.

use super::model::Dft;
use super::{Lcm, STARTS, even};
use crate::core::error::{Error, Result};
use crate::solvers::space::C32;
use num_complex::Complex64 as C64;
use std::f64::consts::{PI, TAU};

/// Ridge of the start's linear fit, relative to its diagonal: overlapping signals share.
const RIDGE: f64 = 1e-3;
/// Least pivot of the correlation matrix of the basis.
const DEPENDENT: f64 = 1e-8;

/// The four cubic B-splines at `x` in `[0, 1)` of a knot interval.
fn cubic(x: f64) -> [f64; 4] {
    let y = 1.0 - x;
    [
        y * y * y / 6.0,
        (3.0 * x * x * x - 6.0 * x * x + 4.0) / 6.0,
        (3.0 * y * y * y - 6.0 * y * y + 4.0) / 6.0,
        x * x * x / 6.0,
    ]
}

/// The first of the four splines at the fraction `at` of the window, and their values.
pub(in super::super) fn spline(splines: usize, at: f64) -> [f64; 5] {
    let intervals = splines - 3;
    let u = at * intervals as f64;
    let first = (u.floor().max(0.0) as usize).min(intervals - 1);
    let [a, b, c, d] = cubic(u - first as f64);
    [first as f64, a, b, c, d]
}

/// The smallest `L` with `L L^H = g`, in place, and the least relative pivot with its row.
fn cholesky(g: &mut [C64], n: usize) -> (f64, usize) {
    let (mut least, mut at) = (f64::INFINITY, 0);
    for j in 0..n {
        let size = g[j * n + j].re;
        for c in 0..=j {
            let mut v = g[j * n + c];
            for l in 0..c {
                v -= g[j * n + l] * g[c * n + l].conj();
            }
            if c < j {
                g[j * n + c] = v / g[c * n + c].re;
            } else {
                let share = v.re / size;
                if share.is_nan() || share < least {
                    (least, at) = (share, j);
                }
                g[j * n + j] = C64::new(v.re.max(f64::MIN_POSITIVE).sqrt(), 0.0);
            }
        }
    }
    (least, at)
}

/// The rows of basis signal `row` (unit or not) broadened by `width` Hz.
fn rows_of(job: &Lcm, row: &[C64], width: f64, dft: &mut Dft) -> Vec<C64> {
    let step = PI * width * job.dt;
    let wave: Vec<C64> = (row.iter().enumerate())
        .map(|(n, v)| v * (-step * n as f64).exp())
        .collect();
    match job.window {
        None => wave[job.skip..].to_vec(),
        Some(w) => dft.window(&wave, &w),
    }
}

pub(in super::super) fn build(method: &str, job: &Lcm, basis: &[C32]) -> Result<Vec<f64>> {
    let (k, n, r, b) = (job.k, job.n, job.rows(), job.splines());
    let mut dft = Dft::new(job);
    let mut unit: Vec<C64> = (basis.iter())
        .map(|z| C64::new(z.re.into(), z.im.into()))
        .collect();
    let mut table = Vec::with_capacity(job.table_len());
    for (m, row) in unit.chunks_mut(n).enumerate() {
        let all: f64 = row.iter().map(C64::norm_sqr).sum();
        let seen: f64 = rows_of(job, row, 0.0, &mut dft)
            .iter()
            .map(C64::norm_sqr)
            .sum();
        // The rows of a window hold twice the energy of the samples; the tails of lines outside it
        // are no signal to fit.
        let least = if job.window.is_some() { 0.02 } else { 1e-4 };
        if all.is_nan() || all <= 0.0 || seen < least * all {
            return Err(Error::Value(format!(
                "{method}: basis signal {m} has less than {} % of its energy in the fitted {}",
                if job.window.is_some() { 1.0 } else { 0.01 },
                match job.window {
                    Some(_) => "ppm window (are its axis and sign those of ppm_centre?)",
                    None => "samples",
                }
            )));
        }
        let norm = seen.sqrt();
        table.push(norm);
        row.iter_mut().for_each(|v| *v /= norm);
    }
    table.resize(even(k), 0.0);
    table.extend(unit.iter().flat_map(|z| [z.re, z.im]));
    let splines: Vec<[f64; 5]> = match b {
        0 => vec![],
        _ => (0..r)
            .map(|i| spline(b, i as f64 / (r - 1) as f64))
            .collect(),
    };
    table.extend(splines.iter().flatten());
    table.resize(even(table.len()), 0.0);
    let c = k + b;
    let columns = |width: f64, dft: &mut Dft| {
        let mut m: Vec<Vec<C64>> = (unit.chunks(n))
            .map(|row| rows_of(job, row, width, dft))
            .collect();
        for j in 0..b {
            let at = |s: &[f64; 5]| {
                let i = j.wrapping_sub(s[0] as usize);
                C64::new(if i < 4 { s[1 + i] } else { 0.0 }, 0.0)
            };
            m.push(splines.iter().map(at).collect());
        }
        m
    };
    let gram = |m: &[Vec<C64>]| {
        let mut g = vec![C64::ZERO; m.len() * m.len()];
        for (i, a) in m.iter().enumerate() {
            for (j, b) in m[..=i].iter().enumerate() {
                g[i * m.len() + j] = a.iter().zip(b).map(|(a, b)| a.conj() * b).sum();
            }
        }
        g
    };
    let bare = columns(0.0, &mut dft);
    let (least, at) = cholesky(&mut gram(&bare[..k]), k);
    if least.is_nan() || least < DEPENDENT {
        return Err(Error::Value(format!(
            "{method}: basis signal {at} is a combination of those before it, so its amplitude is \
             not defined; drop it or merge them"
        )));
    }
    for share in STARTS {
        let m = columns(share * job.widest, &mut dft);
        let mut g = gram(&m);
        if let Some(w) = job.window {
            penalty(b, w.smooth, |i, j, v| {
                if j <= i {
                    g[(k + i) * c + k + j] += v;
                }
            });
        }
        (0..c).for_each(|j| g[j * c + j] *= 1.0 + RIDGE);
        cholesky(&mut g, c);
        // V = L^-1 C^H, a row at a time.
        let mut v = vec![C64::ZERO; c * r];
        for j in 0..c {
            let (done, row) = v.split_at_mut(j * r);
            let row = &mut row[..r];
            row.iter_mut().zip(&m[j]).for_each(|(o, z)| *o = z.conj());
            for l in 0..j {
                let f = g[j * c + l];
                (row.iter_mut().zip(&done[l * r..][..r])).for_each(|(o, d)| *o -= f * d);
            }
            let d = 1.0 / g[j * c + j].re;
            row.iter_mut().for_each(|o| *o *= d);
        }
        table.extend(v.iter().flat_map(|z| [z.re, z.im]));
        let mut back = vec![C64::ZERO; c * c];
        // L^-1 by columns, stored as its conjugate transpose.
        for j in 0..c {
            for i in j..c {
                let mut x = C64::new(f64::from(u8::from(i == j)), 0.0);
                for l in j..i {
                    x -= g[i * c + l] * back[j * c + l].conj();
                }
                back[j * c + i] = (x / g[i * c + i].re).conj();
            }
        }
        table.extend(back.iter().flat_map(|z| [z.re, z.im]));
    }
    if let Some(w) = job.window {
        table.extend((0..w.m).flat_map(|j| {
            let (sin, cos) = (-TAU * j as f64 / w.m as f64).sin_cos();
            [cos, sin]
        }));
    }
    Ok(table)
}

/// The entries of `weight D2^T D2` over `b` coefficients.
#[inline(always)]
pub(in super::super) fn penalty(b: usize, weight: f64, mut add: impl FnMut(usize, usize, f64)) {
    const D: [f64; 3] = [1.0, -2.0, 1.0];
    for row in 0..b.saturating_sub(2) {
        for (i, x) in D.iter().enumerate() {
            for (j, y) in D.iter().enumerate() {
                add(row + i, row + j, weight * x * y);
            }
        }
    }
}
