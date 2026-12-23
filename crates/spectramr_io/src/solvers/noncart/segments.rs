//! The time segmentation of an off-resonance phase (Sutton, Noll and Fessler 2003):
//! `exp(+i 2 pi f t) ~ sum_l b_l(t) exp(+i 2 pi f tau_l)`, `tau_l` equispaced over the readout and
//! `b(t)` the least-squares interpolator over the histogram of the field map.

use crate::core::error::Result;
use crate::core::scoped_par::{map_runs, threads, threads_for};
use crate::kernels::linalg::chol::cholesky_herm;
use num_complex::Complex;
use std::collections::HashMap;
use std::f64::consts::TAU;

type C64 = Complex<f64>;
const BINS: usize = 256;

/// The histogram of `f` (Hz) as (bin centre, count).
fn histogram(f: &[f32]) -> Vec<(f64, f64)> {
    let (lo, hi) = (f.iter()).fold((f64::MAX, f64::MIN), |(a, b), &v| {
        (a.min(f64::from(v)), b.max(f64::from(v)))
    });
    let step = ((hi - lo) / BINS as f64).max(f64::MIN_POSITIVE);
    let mut count = vec![0.0; BINS];
    for &v in f {
        count[(((f64::from(v) - lo) / step) as usize).min(BINS - 1)] += 1.0;
    }
    (count.iter().enumerate())
        .filter(|(_, c)| **c > 0.0)
        .map(|(k, &c)| (lo + (k as f64 + 0.5) * step, c))
        .collect()
}

/// The segment times over `t`.
pub fn times(t: &[f32], segments: usize) -> Vec<f64> {
    let (lo, hi) = (t.iter()).fold((f64::MAX, f64::MIN), |(a, b), &v| {
        (a.min(f64::from(v)), b.max(f64::from(v)))
    });
    let step = (hi - lo) / (segments.max(2) - 1) as f64;
    (0..segments).map(|l| lo + step * l as f64).collect()
}

/// `b_l(t_j)`, `(segments, M)`, for the field `f` and the sample times `t`.
pub fn interpolators(f: &[f32], t: &[f32], tau: &[f64]) -> Result<Vec<C64>> {
    let (l, m) = (tau.len(), t.len());
    let hist = histogram(f);
    // e[k][i] = exp(i 2 pi f_k tau_i).
    let e: Vec<Vec<C64>> = (hist.iter())
        .map(|&(f, _)| (tau.iter()).map(|&s| C64::cis(TAU * f * s)).collect())
        .collect();
    let mut g = vec![C64::default(); l * l];
    for (row, &(_, h)) in e.iter().zip(&hist) {
        for i in 0..l {
            for j in 0..l {
                g[i * l + j] += row[i].conj() * row[j] * h;
            }
        }
    }
    // The exponentials are nearly dependent; a ridge keeps the factor finite.
    let ridge = 1e-10 * (0..l).map(|i| g[i * l + i].re).sum::<f64>() / l as f64;
    (0..l).for_each(|i| g[i * l + i] += ridge);
    let chol = cholesky_herm(&g, l)?;
    let solve = |tj: f32| {
        let mut x = vec![C64::default(); l];
        for (row, &(f, h)) in e.iter().zip(&hist) {
            let at = C64::cis(TAU * f * f64::from(tj)) * h;
            x.iter_mut().zip(row).for_each(|(x, e)| *x += e.conj() * at);
        }
        for i in 0..l {
            let v = x[i] - (0..i).map(|k| chol[i * l + k] * x[k]).sum::<C64>();
            x[i] = v / chol[i * l + i];
        }
        for i in (0..l).rev() {
            let v = x[i]
                - (i + 1..l)
                    .map(|k| chol[k * l + i].conj() * x[k])
                    .sum::<C64>();
            x[i] = v / chol[i * l + i].conj();
        }
        x
    };
    // Interleaves repeat their sample times: one solve per distinct time.
    let mut seen = HashMap::new();
    let mut distinct = Vec::new();
    let of: Vec<usize> = (t.iter())
        .map(|&v| {
            *seen.entry(v.to_bits()).or_insert_with(|| {
                distinct.push(v);
                distinct.len() - 1
            })
        })
        .collect();
    let work = 16 * distinct.len() * hist.len() * l;
    let threads = threads_for(work, threads()?);
    let columns = map_runs(&distinct, threads, |run| {
        run.iter().map(|&v| solve(v)).collect::<Vec<_>>()
    });
    let columns: Vec<Vec<C64>> = columns.into_iter().flatten().collect();
    let mut out = vec![C64::default(); l * m];
    for (j, &d) in of.iter().enumerate() {
        (0..l).for_each(|i| out[i * m + j] = columns[d][i]);
    }
    Ok(out)
}
