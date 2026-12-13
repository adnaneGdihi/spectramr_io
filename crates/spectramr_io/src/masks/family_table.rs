//! The weights a family draws its units from: a function of `(h, w)` and the family's
//! parameters, never of the draw. The host draw (`family_draw.rs`) and the device kernels read
//! this one table, so the two cannot disagree on a density.

use super::super::core::error::Result;
use super::super::kernels::math::axis::linspace_f32;
use super::family::Family;
use super::line_sets::{gaussian_weights, variable_density_weights};
use super::points::{core_disc, patch_ranked};
use super::rules::{center_patch, lines_of, py_round, radius_grid};

/// `1 / (1 + (r / (r_max 0.3))^p)` in float32, torch's `pow` fast path at 2.
fn density(r: &[f32], r_max: f64, p: f64) -> Vec<f64> {
    let d = (r_max * 0.3) as f32;
    r.iter()
        .map(|&v| {
            let q = v / d;
            let q = if p == 2.0 { q * q } else { q.powf(p as f32) };
            f64::from(1.0 / (1.0 + q))
        })
        .collect()
}

/// CAVA's normalised `exp(-5 r)` on the `[-1, 1]` grid, zero on `patch`.
pub fn cava_table(h: usize, w: usize, patch: &[u8]) -> Vec<f32> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut p: Vec<f32> = (0..h * w)
        .map(|i| {
            let (y, x) = (ys[i / w], xs[i % w]);
            if patch[i] != 0 {
                0.0
            } else {
                ((y * y + x * x).sqrt() * -5.0).exp()
            }
        })
        .collect();
    let sum: f32 = p.iter().sum();
    if sum > 0.0 {
        p.iter_mut().for_each(|v| *v /= sum);
    }
    p
}

impl Family {
    /// The family's per-unit weights (lines for `VdCartesian1d` and line `DensityNested`, else
    /// bins), zero where the unit belongs to the core and so is never drawn; CAVA's table is its
    /// score before jitter. Empty for a family that draws no weighted order.
    pub fn table(&self, h: usize, w: usize) -> Result<Vec<f64>> {
        let total = h * w;
        Ok(match self {
            Family::VdCartesian1d {
                rows,
                center_fraction,
                density_power,
                ..
            } => {
                let n = lines_of(h, w, *rows).0;
                let raw = variable_density_weights(n, *density_power);
                let sum: f64 = raw.iter().sum();
                let mut wts: Vec<f64> = raw.iter().map(|&v| f64::from((v / sum) as f32)).collect();
                let k = py_round(n as f64 * center_fraction).max(1);
                let start = (n as i64 - k).div_euclid(2);
                for l in start.max(0)..(start + k).min(n as i64) {
                    wts[l as usize] = 0.0;
                }
                wts
            }
            Family::Vd2dGaussian {
                core_fraction,
                sigma_scaling,
                ..
            } => {
                let std_scale = 1.0 / (sigma_scaling * 0.5 + 0.01);
                let norm = |v: Vec<f64>| {
                    let t: f64 = v.iter().sum();
                    v.into_iter().map(|x| x / t).collect::<Vec<_>>()
                };
                let (py, px) = (
                    norm(gaussian_weights(h, std_scale)),
                    norm(gaussian_weights(w, std_scale)),
                );
                let mut wts: Vec<f64> = (0..total)
                    .map(|i| f64::from((py[i / w] * px[i % w]) as f32))
                    .collect();
                patch_ranked(h, w, *core_fraction)?
                    .iter()
                    .for_each(|&i| wts[i as usize] = 0.0);
                wts
            }
            Family::VariableDensity {
                core_fraction,
                density_power,
                ..
            } => {
                let r = radius_grid(h, w);
                let r_max = (((h / 2) * (h / 2) + (w / 2) * (w / 2)) as f64).sqrt();
                let mut wts = density(&r, r_max, *density_power);
                let (_, inside) = core_disc(h, w, *core_fraction);
                wts.iter_mut()
                    .zip(&inside)
                    .filter(|(_, c)| **c)
                    .for_each(|(v, _)| *v = 0.0);
                wts
            }
            Family::DensityNested {
                line_rows,
                core_fraction,
                density_power,
                ..
            } => {
                let (r, bound) = match line_rows {
                    None => (
                        radius_grid(h, w),
                        ((total as f64 * core_fraction).max(1.0) / std::f64::consts::PI).sqrt(),
                    ),
                    Some(rows) => {
                        let n = lines_of(h, w, *rows).0;
                        let dc = (n / 2) as f32;
                        (
                            (0..n).map(|l| (l as f32 - dc).abs()).collect(),
                            (n as f64 * core_fraction).max(1.0) / 2.0,
                        )
                    }
                };
                let r_max = f64::from(r.iter().copied().fold(0f32, f32::max).max(1.0));
                let mut wts = density(&r, r_max, *density_power);
                let b = bound as f32;
                wts.iter_mut()
                    .zip(&r)
                    .filter(|(_, v)| **v <= b)
                    .for_each(|(x, _)| *x = 0.0);
                wts
            }
            Family::Cava {
                center_fraction, ..
            } => {
                let mut patch = vec![0u8; total];
                center_patch(&mut patch, h, w, *center_fraction)?;
                cava_table(h, w, &patch)
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
            _ => Vec::new(),
        })
    }
}
