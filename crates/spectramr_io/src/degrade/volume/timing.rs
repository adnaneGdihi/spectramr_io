//! `blocks/acquisition_timing.py`: when each `(slice or kz, ky)` line is acquired (`line_times`,
//! float32 seconds, row-major `[D, H]`) and its grouping into `n` consecutive shots (`shot_index`).

use super::super::super::core::error::{Error, Result};
use super::geometry::{Geometry, LineOrder, Mode, SliceOrder};

/// The line slots in units of TR, as the owner's builders return them (float64).
fn slots(g: &Geometry, d: usize, h: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(d * h);
    match g.mode {
        Mode::Multislice2d => match g.slice_order {
            SliceOrder::Sequential => {
                (0..d).for_each(|k| (0..h).for_each(|ky| out.push((k * h + ky) as f64)));
            }
            SliceOrder::Interleaved => {
                let mut rank = vec![0usize; d];
                for (r, k) in (0..d).step_by(2).chain((1..d).step_by(2)).enumerate() {
                    rank[k] = r;
                }
                (0..d).for_each(|k| {
                    (0..h).for_each(|ky| out.push(ky as f64 + rank[k] as f64 / d as f64));
                });
            }
        },
        Mode::Volume3d => match g.line_order {
            LineOrder::Linear | LineOrder::KyInner => {
                (0..d).for_each(|k| (0..h).for_each(|ky| out.push((k * h + ky) as f64)));
            }
            LineOrder::KzInner => {
                (0..d).for_each(|k| (0..h).for_each(|ky| out.push((ky * d + k) as f64)));
            }
            LineOrder::Centric => {
                let key = |k: usize, ky: usize| {
                    let (dz, dy) = (k as i64 - (d / 2) as i64, ky as i64 - (h / 2) as i64);
                    (dz * h as i64).pow(2) + (dy * d as i64).pow(2)
                };
                let mut order: Vec<usize> = (0..d * h).collect();
                order.sort_by_key(|&i| key(i / h, i % h));
                let mut rank = vec![0f64; d * h];
                order
                    .iter()
                    .enumerate()
                    .for_each(|(r, &i)| rank[i] = r as f64);
                out = rank;
            }
        },
    }
    out
}

/// `line_times`: `f32(f64(slot) * tr_s)` for each line, `[D, H]` row-major.
pub fn line_times(g: &Geometry, d: usize, h: usize, tr_s: f64) -> Result<Vec<f32>> {
    if tr_s.is_nan() || tr_s <= 0.0 {
        return Err(Error::Value(format!("tr_s must be > 0, got {tr_s}")));
    }
    if d < 1 || h < 1 {
        return Err(Error::Value(format!("sizes must be >= 1, got ({d}, {h})")));
    }
    Ok(slots(g, d, h)
        .into_iter()
        .map(|s| (s * tr_s) as f32)
        .collect())
}

/// `line_times` in units of TR, and each line's rank in acquisition order.
pub(crate) fn line_ranks(g: &Geometry, d: usize, h: usize) -> Result<(Vec<f32>, Vec<u32>)> {
    let times = line_times(g, d, h, 1.0)?;
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut rank = vec![0u32; times.len()];
    order
        .iter()
        .enumerate()
        .for_each(|(r, &l)| rank[l] = r as u32);
    Ok((times, rank))
}

/// `shot_index`: lines grouped into `n_shots` consecutive-in-time groups, `rank * n_shots / n`.
pub fn shot_index(times: &[f32], n_shots: usize) -> Result<Vec<usize>> {
    let n = times.len();
    if !(1..=n).contains(&n_shots) {
        return Err(Error::Value(format!(
            "n_shots must be in [1, {n}], got {n_shots}"
        )));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut shot = vec![0usize; n];
    order
        .iter()
        .enumerate()
        .for_each(|(r, &i)| shot[i] = r * n_shots / n);
    Ok(shot)
}
