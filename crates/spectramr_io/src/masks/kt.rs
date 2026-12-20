//! `kt_vd_gaussian` (`infrastructure/physics/kt_sampling.py`, `kt_variable_density_mask`): a
//! Gaussian variable-density k-t mask over a `(ky, kz)` grid, one per leading `(E, T)` frame, each
//! with exactly `round(N / R)` samples: the centred box, then Gumbel-top-k of the log density.
//! The box's side on each axis is the band of [`AcsRule::RoundOnDc`] with `min: 1`, the owner's
//! `max(1, round(n f))` lines starting at `n // 2 - k // 2`.
//!
//! Given the owner's uniforms the selection is the owner's: keys `log p - log(-log u)` in float32
//! (`linspace` as torch's), centre keys `+inf`, the top `budget` per frame
//! (`kernels/select::topk_into`). The log is the crate's Cephes `logf` (`rng::normal::ln`, the
//! device's `cephes_ln`), bitwise the device's; against torch's it can move a key by an ulp, which
//! changes the mask only where two keys tie within that ulp at the budget's edge.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::select::topk_into;
use super::super::rng::normal::ln;
use super::rules::{AcsRule, acs_lines, py_round};

/// The centre box's rule on each axis.
pub const KT_ACS: AcsRule = AcsRule::RoundOnDc { min: 1 };

/// The pattern's parameters and grid.
#[derive(Clone, Debug)]
pub struct KtMask {
    pub grid: [usize; 2],
    pub acceleration: f64,
    pub center_fraction: f64,
    pub sigma: f64,
}

impl KtMask {
    /// The per-frame budget and the centre box (flattened `(ky, kz)`), refused as the owner does.
    pub fn plan(&self) -> Result<(usize, Vec<bool>)> {
        let (r, cf, s) = (self.acceleration, self.center_fraction, self.sigma);
        if r.is_nan() || r < 1.0 {
            return Err(Error::Value(format!("acceleration must be >= 1, got {r}")));
        }
        if s.is_nan() || s <= 0.0 || !(0.0..1.0).contains(&cf) {
            return Err(Error::Value(format!(
                "need sigma > 0 and 0 <= center_fraction < 1; got {s}, {cf}"
            )));
        }
        let [h, w] = self.grid;
        let budget = py_round((h * w) as f64 / r) as usize;
        let box_of = |n: usize| acs_lines(n, cf, KT_ACS);
        let (rows, cols) = (box_of(h), box_of(w));
        let centre: Vec<bool> = (0..h * w)
            .map(|i| rows.contains(&(i / w)) && cols.contains(&(i % w)))
            .collect();
        let n_centre = centre.iter().filter(|&&b| b).count();
        if n_centre > budget {
            return Err(Error::Value(format!(
                "the centre box holds {n_centre} points but R={r} allows {budget} per frame on a \
                 ({h}, {w}) grid; lower center_fraction or acceleration"
            )));
        }
        Ok((budget, centre))
    }

    /// The mask (`1.0` sampled) of `frames` frames from the owner's `uniform` (`frames * N`).
    pub fn mask(&self, frames: usize, uniform: &[f32]) -> Result<Vec<f32>> {
        self.mask_with(frames, uniform, false)
    }

    /// [`mask`](Self::mask) over a 1-D `(ky,)` grid (`grid_ndim=1`: `grid` is `[n, 1]` and the
    /// density has no second axis) when `line`, else over the 2-D grid.
    pub fn mask_with(&self, frames: usize, uniform: &[f32], line: bool) -> Result<Vec<f32>> {
        if line && self.grid[1] != 1 {
            return Err(Error::Value(format!(
                "a 1-D k-t grid is [n, 1], got {:?}",
                self.grid
            )));
        }
        let (budget, centre) = self.plan()?;
        let [h, w] = self.grid;
        let n = h * w;
        let (gy, gz) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
        let two_s2 = (2.0 * self.sigma.powf(2.0)) as f32;
        let log_p: Vec<f32> = (0..n)
            .map(|i| {
                let (a, b) = (gy[i / w], if line { 0.0 } else { gz[i % w] });
                -(a * a + b * b) / two_s2
            })
            .collect();
        let (lo, hi) = (1e-12f64 as f32, (1.0 - 1e-7f64) as f32);
        let mut out = vec![0.0f32; frames * n];
        let (mut keys, mut vals, mut idx, mut scratch) = (
            vec![0.0f32; n],
            vec![0.0f32; budget],
            vec![0i64; budget],
            vec![0usize; n],
        );
        for (fr, u) in uniform.chunks_exact(n).take(frames).enumerate() {
            for i in 0..n {
                let v = u[i].clamp(lo, hi);
                keys[i] = if centre[i] {
                    f32::INFINITY
                } else {
                    log_p[i] - ln(-ln(v))
                };
            }
            topk_into(&keys, budget, true, &mut vals, &mut idx, &mut scratch)?;
            for &i in &idx {
                out[fr * n + i as usize] = 1.0;
            }
        }
        Ok(out)
    }
}
