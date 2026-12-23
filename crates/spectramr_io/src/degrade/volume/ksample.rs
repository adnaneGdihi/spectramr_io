//! The 3-D sampling masks of [`super::kspace`] (`degradations/volume/sampling.py`,
//! `blocks/kspace_masks_3d.py`): `cartesian_undersamp`, `vd_cartesian`, `vd_undersamp`,
//! `partial_fourier`.

use super::super::super::core::error::{Error, Result};
use super::super::super::masks::rules::py_round;
use super::super::draws::Kind;
use super::super::grid::unit_axis;
use super::super::lines::{PartialFourier, finite};
use super::super::undersample::{Cartesian, Vd2d, VdCartesian, calibrate};
use super::kspace::{KspacePlan, mul, wrap};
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
    let acs = |n: usize| ((n as f64 * cf) as usize).max(1);
    let (az, ay) = (acs(d), acs(h));
    let (z0, y0) = (d / 2 - az / 2, h / 2 - ay / 2);
    let mut block = vec![0f32; d * h];
    for k in z0..z0 + az {
        block[k * h + y0..k * h + y0 + ay].fill(1.0);
    }
    let free: Vec<usize> = (0..d * h).filter(|&i| block[i] == 0.0).collect();
    let target = py_round(finite((d * h) as f64 / r)?);
    let n_outer = (target - (az * ay) as i64).max(0) as usize;
    let mut mask = block.repeat(b);
    if n_outer == 0 {
        return mul(mask, b, 1);
    }
    let (name, per) = match alpha {
        None => ("perm", free.len()),
        Some(_) => ("lines", n_outer),
    };
    let given = v.ctx.draws.take(name);
    if given.is_some_and(|g| g.len() != b * per) {
        return Err(Error::Value(format!(
            "draw {name:?} needs {b} x {per} values"
        )));
    }
    let weights: Vec<f64> = alpha.map_or_else(Vec::new, |a| {
        let (kz, ky) = (unit_axis(d), unit_axis(h));
        free.iter()
            .map(|&i| f64::from(density(kz[i / h].powi(2) + ky[i % h].powi(2), a)))
            .collect()
    });
    for (s, m) in mask.chunks_mut(d * h).enumerate() {
        // Line indices: the owner's picks (`lines`) as they are, else positions in the free pool.
        let picks: Vec<usize> = match (given, alpha) {
            (Some(g), _) => g[s * per..(s + 1) * per]
                .iter()
                .map(|&x| x as usize)
                .collect(),
            (None, a) => {
                let mut o = vec![0u64; per];
                let stream = v.ctx.stream()?;
                match a {
                    None => stream.permutation_into(s as u64, &mut o)?,
                    Some(_) => stream.sample_weighted_into(s as u64, &weights, &mut o)?,
                }
                o.iter().map(|&x| x as usize).collect()
            }
        };
        let pool = given.is_none() || alpha.is_none();
        for &p in picks.iter().take(n_outer) {
            let line = if pool { free.get(p).copied() } else { Some(p) };
            match line.and_then(|l| m.get_mut(l)).filter(|v| **v == 0.0) {
                Some(v) => *v = 1.0,
                None => {
                    return Err(Error::Value(format!(
                        "draw {name:?} must pick {n_outer} distinct lines outside the ACS block"
                    )));
                }
            }
        }
    }
    mul(mask, b, 1)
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
        let (kz, ky, kx) = (unit_axis(d), unit_axis(h), unit_axis(w));
        // The always-kept centre block, `min(5, n)` per axis.
        let dc = |i: usize, n: usize| {
            let m = n.min(5);
            (n / 2 - m / 2..n / 2 - m / 2 + m).contains(&i)
        };
        // `thr` is p in float32; `centre` marks the DC block, `outer` the values calibrated.
        let n = d * h * w;
        let (mut thr, mut centre) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (k, &z) in kz.iter().enumerate() {
            for (j, &y) in ky.iter().enumerate() {
                for (i, &x) in kx.iter().enumerate() {
                    thr.push(density(z * z + y * y + x * x, alpha));
                    centre.push(dc(k, d) && dc(j, h) && dc(i, w));
                }
            }
        }
        let outer: Vec<f32> = thr
            .iter()
            .zip(&centre)
            .filter_map(|(&p, &c)| (!c).then_some(p))
            .collect();
        let n_dc = n - outer.len();
        let c = if outer.is_empty() {
            0.0
        } else {
            let target = ((n as f64 / r - n_dc as f64) / outer.len() as f64).max(0.0);
            calibrate(&outer, target as f32)
        };
        for (p, &dc) in thr.iter_mut().zip(&centre) {
            *p = if dc { 1.0 } else { (c * *p).min(1.0) };
        }
        let u = v.ctx.draw("rand", Kind::Uniform, b, n)?;
        wrap(KspacePlan::Bernoulli {
            thr,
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
            false => 1,
        };
        let width = if kx { w } else { 1 };
        let mask = (0..d * h * width)
            .map(|i| {
                let (k, j, x) = (i / (h * width), i / width % h, i % width);
                f32::from(u8::from(k < nz && j < ny && x < nx))
            })
            .collect();
        mul(mask, 1, width)
    }
}
