//! `kt_vd_gaussian` (`infrastructure/physics/kt_sampling.py`, `kt_variable_density_mask`): a
//! Gaussian variable-density k-t mask over a `(ky, kz)` grid, one per leading `(E, T)` frame, each
//! with exactly `round(N / R)` samples: the centred box, then Gumbel-top-k of the log density.
//! The box's side on each axis is the band of [`AcsRule::RoundOnDc`] with `min: 1`, the owner's
//! `max(1, round(n f))` lines starting at `n // 2 - k // 2`.
//!
//! Given the owner's uniforms the selection is the owner's: keys `log p - log(-log u)` in float32
//! (`linspace` as torch's), centre keys `+inf`, the top `budget` per frame, the lower index first
//! among equal keys (`kernels/select::topk_into`'s rule, without its sort: a mask has no order).
//! Frames run on `threads`; the masks do not depend on the count. The log is the crate's Cephes
//! `logf` (`rng::normal::ln`, the device's `cephes_ln`), bitwise the device's; against torch's it can
//! move a key by an ulp, which changes the mask only where two keys tie within that ulp at the
//! budget's edge.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::select::Ordered;
use super::super::rng::normal::ln;
use super::rules::{AcsRule, acs_lines, py_round};
use multiversion::multiversion;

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
        let n = self.grid[0] * self.grid[1];
        if uniform.len() != frames * n {
            return Err(Error::Value(format!(
                "{frames} k-t frames of {n} points need as many uniforms, got {}",
                uniform.len()
            )));
        }
        let mut out = vec![0.0f32; frames * n];
        self.fill(false, scoped_par::threads()?, &mut out, |f, u| {
            u.copy_from_slice(&uniform[f * n..][..n]);
            Ok(())
        })?;
        Ok(out)
    }

    /// The masks of `dst`'s frames, frame `f` from the `N` uniforms `uniform(f, buf)` writes. `line`
    /// is a 1-D `(ky,)` grid (`grid_ndim=1`: `grid` is `[n, 1]`, no second axis in the density).
    pub fn fill(
        &self,
        line: bool,
        threads: usize,
        dst: &mut [f32],
        uniform: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        if line && self.grid[1] != 1 {
            return Err(Error::Value(format!(
                "a 1-D k-t grid is [n, 1], got {:?}",
                self.grid
            )));
        }
        let (budget, centre) = self.plan()?;
        let [h, w] = self.grid;
        let n = h * w;
        if budget == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        let (gy, gz) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
        let two_s2 = (2.0 * self.sigma.powf(2.0)) as f32;
        // A Gumbel draw is finite, so an infinite log density is an infinite key.
        let log_p: Vec<f32> = (0..n)
            .map(|i| {
                let (a, b) = (gy[i / w], if line { 0.0 } else { gz[i % w] });
                if centre[i] {
                    f32::INFINITY
                } else {
                    -(a * a + b * b) / two_s2
                }
            })
            .collect();
        // Per point: the uniform, its key, the key's copy and the mask, 4 bytes each.
        let t = scoped_par::threads_for(4 * size_of_val(dst), threads);
        scoped_par::try_for_each_run(dst, n, t, |first, run| {
            let (mut keys, mut scratch) = (vec![0u32; n], vec![0u32; n]);
            for (k, frame) in run.chunks_exact_mut(n).enumerate() {
                uniform(first + k, frame)?;
                order_keys(frame, &log_p, &mut keys);
                scratch.copy_from_slice(&keys);
                let least = *scratch.select_nth_unstable(n - budget).1;
                let mut extra = at_least(&keys, least, frame) - budget;
                for (o, &key) in frame.iter_mut().zip(&keys).rev() {
                    if extra == 0 {
                        break;
                    }
                    if key == least {
                        *o = 0.0;
                        extra -= 1;
                    }
                }
            }
            Ok(())
        })
    }
}

/// The Gumbel-perturbed log densities `log_p - ln(-ln u)` as [`Ordered`] keys.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn order_keys(u: &[f32], log_p: &[f32], keys: &mut [u32]) {
    let (lo, hi) = (1e-12f64 as f32, (1.0 - 1e-7f64) as f32);
    for ((k, &u), &p) in keys.iter_mut().zip(u).zip(log_p) {
        *k = (p - ln(-ln(u.clamp(lo, hi)))).key() as u32;
    }
}

/// `out = 1.0` where the key is at least `least`, else `0.0`; how many are.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn at_least(keys: &[u32], least: u32, out: &mut [f32]) -> usize {
    let mut count = 0u32;
    for (o, &k) in out.iter_mut().zip(keys) {
        let on = k >= least;
        *o = if on { 1.0 } else { 0.0 };
        count += u32::from(on);
    }
    count as usize
}
