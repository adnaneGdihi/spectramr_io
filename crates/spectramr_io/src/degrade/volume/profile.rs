//! The slice-profile and hop-interval helpers of `catalogue/multislice_common.py`, shared by the
//! multislice axes. Slice positions are in units of the slice pitch.

use super::super::super::core::error::{Error, Result};
use super::geometry::Geometry;
use super::timing::line_times;

/// `SIGMA_PER_THICKNESS`: the Gaussian std of the real profile at theta = 1, in thicknesses.
pub const SIGMA_PER_THICKNESS: f64 = 0.5;

/// `positive(name, key, value)`: a number above zero, as the owner's check words it.
pub fn positive(name: &str, key: &str, v: f64, shown: &str) -> Result<f64> {
    if v > 0.0 {
        Ok(v)
    } else {
        Err(Error::Value(format!(
            "{name}: {key} must be a positive number, got {shown}"
        )))
    }
}

/// Unit-height profile at offset `u`: a rect of width `thickness` convolved with a Gaussian.
fn response(u: f64, thickness: f64, sigma: f64) -> f64 {
    let r = 1.0 / (std::f64::consts::SQRT_2 * sigma);
    0.5 * (libm::erf((u + thickness / 2.0) * r) - libm::erf((u - thickness / 2.0) * r))
}

/// `profile_taps`: weights of the slices a slice integrates (pitch 1), `[2J + 1]`, sum 1.
pub fn profile_taps(thickness: f64, sigma: f64) -> Vec<f64> {
    const GRID: usize = 256;
    let half = (thickness / 2.0 + 6.0 * sigma - 0.5).ceil() as i64 + 1;
    let w: Vec<f64> = (-half..=half)
        .map(|j| {
            let sum: f64 = (0..GRID)
                .map(|i| {
                    response(
                        j as f64 + (i as f64 + 0.5) / GRID as f64 - 0.5,
                        thickness,
                        sigma,
                    )
                })
                .sum();
            sum / GRID as f64
        })
        .collect();
    let total: f64 = w.iter().sum();
    w.into_iter().map(|v| v / total).collect()
}

/// Fraction of a unit voxel at index `k` inside the slab `[-0.5, d - 0.5]` moved by `shift`
/// voxels, in float32 as the owner's `slab_coverage`.
pub fn slab_coverage(shift: f32, k: usize, d: usize) -> f32 {
    let k = k as f32;
    let lo = (k - 0.5).max(shift - 0.5);
    let hi = (k + 0.5).min(shift + (d as f32 - 0.5));
    (hi - lo).clamp(0.0, 1.0)
}

/// `intervals_at`: time (s) from the last excitation of slice `k + o` before `cut[s]` to
/// `t0[k, s]`, `[len(offsets), D, S]` float64, `inf` where `k + o` is outside the stack.
/// `cut = None` is `t0` itself.
#[allow(clippy::too_many_arguments)]
pub fn intervals_at(
    g: &Geometry,
    (d, h): (usize, usize),
    tr_s: f64,
    offsets: &[i64],
    t0: &[f64],
    s: usize,
    cut: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let t: Vec<f64> = line_times(g, d, h, tr_s)?
        .into_iter()
        .map(f64::from)
        .collect();
    let tmax = t.iter().copied().fold(f64::MIN, f64::max);
    let frame = ((tmax / tr_s + 1e-3).floor() + 1.0) * tr_s;
    let mut out = vec![f64::INFINITY; offsets.len() * d * s];
    for (oi, &o) in offsets.iter().enumerate() {
        for k in 0..d {
            let src = k as i64 + o;
            if !(0..d as i64).contains(&src) {
                continue;
            }
            let row = &t[src as usize * h..(src as usize + 1) * h];
            for si in 0..s {
                let at = t0[k * s + si];
                let lim = cut.map_or(at, |c| c[si]);
                let gap = row
                    .iter()
                    .flat_map(|&c| [c, c - frame])
                    .filter(|&c| c < lim)
                    .map(|c| at - c)
                    .fold(f64::INFINITY, f64::min);
                out[(oi * d + k) * s + si] = gap;
            }
        }
    }
    Ok(out)
}

/// `hop_intervals`: [`intervals_at`] on the central ky line, `[len(offsets), D]`.
pub fn hop_intervals(
    g: &Geometry,
    (d, h): (usize, usize),
    tr_s: f64,
    offsets: &[i64],
) -> Result<Vec<f64>> {
    let t: Vec<f64> = line_times(g, d, h, tr_s)?
        .into_iter()
        .map(f64::from)
        .collect();
    let t0: Vec<f64> = (0..d).map(|k| t[k * h + h / 2]).collect();
    intervals_at(g, (d, h), tr_s, offsets, &t0, 1, None)
}
