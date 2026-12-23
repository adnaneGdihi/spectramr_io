//! The 3-D sampling masks of [`super::kspace`] (`degradations/volume/sampling.py`,
//! `blocks/kspace_masks_3d.py`): `cartesian_undersamp`, `vd_cartesian`, `vd_undersamp`,
//! `partial_fourier`.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::centred;
use super::super::super::masks::plane_lines::{self, Plane};
use super::super::super::masks::rules::py_round;
use super::super::draws::Kind;
use super::super::grid::unit_axis;
use super::super::lines::{PartialFourier, finite};
use super::super::undersample::{Cartesian, Vd2d, VdCartesian, calibrate_weighted};
use super::kspace::{KspacePlan, boxed_keep, lines_mask, wrap};
use super::noise::counters;
use super::plan::VolPlan;
use super::{Vol, VolRun};

/// `R = 1 + (R_max - 1) θ`, after the owner's `R_max >= 1`.
fn acceleration(theta: f64, r_max: f64) -> Result<f64> {
    if r_max.is_nan() || r_max < 1.0 {
        return Err(Error::Value(format!("R_max must be >= 1, got {r_max:?}")));
    }
    Ok(1.0 + (r_max - 1.0) * theta)
}

/// `(1 + sqrt(sum k^2))^-alpha` in float32, `k` one squared coordinate per axis.
fn density(k2: f32, alpha: f64) -> f32 {
    (1.0 + k2.sqrt()).powf(-alpha as f32)
}

/// The (kz, ky) line masks of `cartesian_mask_3d`, `[B, D, H]`: the centred ACS block plus the
/// outer budget, uniform (`alpha` none) or weighted.
fn lines(v: &Vol, r_max: f64, cf: f64, alpha: Option<f64>) -> Result<Option<VolPlan>> {
    if !(cf > 0.0 && cf <= 1.0) {
        return Err(Error::Value(format!(
            "center_fraction must be in (0, 1], got {cf:?}"
        )));
    }
    let r = acceleration(v.theta, r_max)?;
    if r <= 1.0 {
        return Ok(None);
    }
    if let Some(a) = alpha.filter(|a| *a < 0.0) {
        return Err(Error::Value(format!("alpha must be >= 0, got {a:?}")));
    }
    let [b, _, d, h, _] = v.shape;
    lines_mask(cartesian_plane(v, (b, d, h), r, cf, alpha)?, b)
}

/// [`plane_lines::line_mask`] at acceleration `r` with the call's draws: `perm` / uniform, or
/// `lines` / weighted by the owner's density.
pub(super) fn cartesian_plane(
    v: &Vol,
    (b, d, h): (usize, usize, usize),
    r: f64,
    cf: f64,
    alpha: Option<f64>,
) -> Result<Vec<f32>> {
    let weight: Option<Vec<f64>> = alpha.map(|a| {
        let (kz, ky) = (unit_axis(d), unit_axis(h));
        (0..d * h)
            .map(|i| f64::from(density(kz[i / h].powi(2) + ky[i % h].powi(2), a)))
            .collect()
    });
    plane_lines::line_mask(
        &Plane {
            samples: b,
            shape: (d, h),
            center_fraction: cf,
            target: py_round(finite((d * h) as f64 / r)?),
            weight: weight.as_deref(),
        },
        |name| v.ctx.draws.take(name),
        || v.ctx.stream(),
    )
}

impl VolRun for Cartesian {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        lines(v, self.R_max, self.center_fraction, None)
    }
}

impl VolRun for VdCartesian {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        lines(v, self.R_max, self.center_fraction, Some(self.alpha))
    }
}

impl VolRun for Vd2d {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let alpha = self.alpha;
        if alpha < 0.0 {
            return Err(Error::Value(format!("alpha must be >= 0, got {alpha:?}")));
        }
        let r = acceleration(v.theta, self.R_max)?;
        if r <= 1.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        // p depends on |i - n / 2| per axis only, so one octant holds it: `count` is how many
        // indices of the axis share an entry, `dc` the always-kept centre block `min(5, n)`.
        let fold = |n: usize| -> Vec<(f32, bool, f64)> {
            let (k, dc) = (unit_axis(n), centred(n, 5));
            (0..=n / 2)
                .map(|f| {
                    let count = 1 + usize::from(f > 0 && n / 2 + f < n);
                    (
                        k[n / 2 - f] * k[n / 2 - f],
                        dc.contains(&(n / 2 - f)),
                        count as f64,
                    )
                })
                .collect()
        };
        let index = [d, h, w].map(|n| (0..n).map(|i| i.abs_diff(n / 2) as u32).collect());
        let (z, y, x) = (fold(d), fold(h), fold(w));
        let (mut thr, mut centre) = (Vec::new(), Vec::new());
        let (mut outer, mut weight) = (Vec::new(), Vec::new());
        for &(kz, cz, nz) in &z {
            for &(ky, cy, ny) in &y {
                for &(kx, cx, nx) in &x {
                    let p = density(kz + ky + kx, alpha);
                    let dc = cz && cy && cx;
                    thr.push(p);
                    centre.push(dc);
                    if !dc {
                        outer.push(p);
                        weight.push(nz * ny * nx);
                    }
                }
            }
        }
        let n = d * h * w;
        let count: f64 = weight.iter().sum();
        let c = if outer.is_empty() {
            0.0
        } else {
            let target = ((n as f64 / r - (n as f64 - count)) / count).max(0.0);
            calibrate_weighted(&outer, |i| weight[i], count, target as f32)
        };
        for (p, &dc) in thr.iter_mut().zip(&centre) {
            *p = if dc { 1.0 } else { (c * *p).min(1.0) };
        }
        let u = v.ctx.draw("rand", Kind::Uniform, b, n)?;
        wrap(KspacePlan::Bernoulli {
            thr,
            index,
            draws: counters(&u),
        })
    }
}

impl VolRun for PartialFourier {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (axis, min) = (self.axis.as_str(), self.min_fraction);
        let (kz, ky, kx) = match axis {
            "ky" => (false, true, false),
            "kz" => (true, false, false),
            "ky+kz" => (true, true, false),
            "kx" => (false, false, true),
            _ => {
                return Err(Error::Value(format!(
                    "axis must be one of ('ky', 'kz', 'ky+kz', 'kx') in 3-D; got '{axis}'"
                )));
            }
        };
        if !(min > 0.5 && min <= 1.0) {
            return Err(Error::Value(format!(
                "min_fraction must be in (0.5, 1], got {min:?}"
            )));
        }
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let frac = 1.0 - (1.0 - min) * v.theta;
        let [_, _, d, h, w] = v.shape;
        let kept = |n: usize, cut: bool| match cut {
            true => py_round(n as f64 * frac) as usize,
            false => n,
        };
        let (nz, ny) = (kept(d, kz), kept(h, ky));
        // The partial echo is cut from the high side by its own rounding.
        let nx = match kx {
            true => w.saturating_sub(py_round(w as f64 * (1.0 - frac)) as usize),
            false => w,
        };
        let low = |n: usize, k: usize| (0..n).map(|i| i < k).collect();
        boxed_keep([low(d, nz), low(h, ny), low(w, nx)])
    }
}
