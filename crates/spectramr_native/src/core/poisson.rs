//! Variable-density Poisson-disc masks, batched. Port of `variable_density_poisson_disc`
//! (`infrastructure/physics/sampling/mask_generator/poisson.py`) and of the per-item draw
//! `_draw_poisson` (`data/transforms/rep_mask_patterns.py`). `src/` calls `poisson_disc` (batch 1,
//! inline) under `SPECTRAMR_POISSON_MASK_BACKEND=native_philox`; default `python`. A batch runs
//! on scoped threads (`scoped_par`, sized by `RAYON_NUM_THREADS`), never the global rayon pool:
//! masks are drawn in DataLoader workers, and a pool inherited across `fork` has no threads.
//! Contract kept from Python:
//! - Inputs: `(H, W)` bool grids; masks are `(H, W)` bool, one per sample.
//! - Density: `rho = min(1, hypot((y - H//2)/(H/2), (x - W//2)/(W/2)))`; each bin carries the
//!   quarter-bin radius `q = round_half_even(4 * radius * (1 + slope * rho))`, so the exclusion
//!   radius grows from `radius` at DC to `radius * (1 + slope)` at the edge, density ~ `1/r^2`.
//! - Distance rule (random sequential adsorption to saturation): bins are visited once in a
//!   uniform random order; a bin is kept unless it lies inside the disc `16 d^2 < q_j^2` of an
//!   earlier kept bin `j`. Order-free consequence: every kept pair has `16 d^2 >= min(q_i, q_j)^2`.
//! - Acceleration and centre: `allowed = support & !calib`, `need = count - |calib|`; the
//!   saturated set is trimmed to a uniform `need`-subset or, when short, topped up uniformly
//!   from `allowed` (top-up bins ignore the discs), then `calib` is added. So `|mask| == count`
//!   exactly, `calib` is fully sampled and the achieved R is `|support| / count`.
//! - `radius` is the caller's; [`bisect_radius`] is Python's bisection on a fixed Philox stream.
//!
//! Where this differs: the RNG is Philox4x32-10 keyed by `(seed, sample_index)`, not torch, so
//! masks match Python in distribution only. Python validates nothing; here a bad radius or slope,
//! `calib` outside `support`, `count <= |calib|` and `count > |support|` raise.

use super::error::Error;
use super::philox::Philox;
use super::scoped_par;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

const ORDER_STREAM: u32 = 0;
const TRIM_STREAM: u32 = 1;
/// Fixed key of the bisection draw, so the radius is a pure function of its arguments.
const BISECT_SEED: u64 = 0x5EED_0FD1_5C00;
const BISECTION_STEPS: usize = 14;

/// The per-bin disc table shared by every sample of a batch (read-only).
pub struct Geometry {
    pub h: usize,
    pub w: usize,
    allowed_idx: Vec<u32>,
    blocked_init: Vec<u8>,
    disc_of: Vec<u32>,
    discs: Vec<(usize, usize)>, // (reach, start in `spans`)
    spans: Vec<i32>,            // half-width per row offset, -1 when the row is empty
}

pub fn check_params(radius: f64, slope: f64) -> Result<(), String> {
    if !(radius.is_finite() && radius >= 0.0) {
        return Err(format!("radius must be finite and >= 0, got {radius}"));
    }
    if !(slope.is_finite() && slope >= 0.0) {
        return Err(format!(
            "density_slope must be finite and >= 0, got {slope}"
        ));
    }
    if 4.0 * radius * (1.0 + slope) > 1e9 {
        return Err(format!(
            "radius {radius} with slope {slope} is out of range"
        ));
    }
    Ok(())
}

/// `q` per bin, bit-for-bit the `quantised` array of the Python function.
pub fn quantised_radius(h: usize, w: usize, radius: f64, slope: f64) -> Vec<i32> {
    let (hc, wc) = ((h / 2) as f64, (w / 2) as f64);
    let (hh, wh) = (h as f64 / 2.0, w as f64 / 2.0);
    let mut q = Vec::with_capacity(h * w);
    for y in 0..h {
        let ky = (y as f64 - hc) / hh;
        for x in 0..w {
            let kx = (x as f64 - wc) / wh;
            let rho = (ky * ky + kx * kx).sqrt().min(1.0);
            q.push(((4.0 * radius) * (1.0 + slope * rho)).round_ties_even() as i32);
        }
    }
    q
}

/// Largest `hw` with `16 (dy^2 + hw^2) < q^2`, or -1 when the row at `dy` misses the disc.
fn half_width(q: i64, dy: i64) -> i64 {
    let room = q * q - 16 * dy * dy; // `16 hw^2 < room`
    if room <= 0 {
        return -1;
    }
    ((room - 1) / 16).isqrt()
}

impl Geometry {
    /// `allowed` is `(h, w)` row-major; the caller has checked `radius`/`slope`.
    pub fn new(allowed: &[bool], h: usize, w: usize, radius: f64, slope: f64) -> Self {
        let q = quantised_radius(h, w, radius, slope);
        let mut distinct = q.clone();
        distinct.sort_unstable();
        distinct.dedup();
        // Offsets beyond the grid never land in it, so rows stop at `h - 1` and columns at
        // `w - 1`: the table costs `distinct * min(reach, h)` whatever the radius.
        let (row_cap, col_cap) = (h as i64 - 1, w as i64 - 1);
        let (mut discs, mut spans) = (Vec::new(), Vec::new());
        for &qv in &distinct {
            let qv = i64::from(qv);
            let reach = (((qv + 3).div_euclid(4)) - 1).clamp(0, row_cap) as usize;
            discs.push((reach, spans.len()));
            for dy in -(reach as i64)..=(reach as i64) {
                spans.push(half_width(qv, dy).min(col_cap) as i32);
            }
        }
        let disc_of = q
            .iter()
            .map(|v| distinct.binary_search(v).unwrap() as u32)
            .collect();
        let allowed_idx = (0..h * w)
            .filter(|&i| allowed[i])
            .map(|i| i as u32)
            .collect();
        let blocked_init = allowed.iter().map(|&a| u8::from(!a)).collect();
        Self {
            h,
            w,
            allowed_idx,
            blocked_init,
            disc_of,
            discs,
            spans,
        }
    }

    /// One saturated set into `kept`; `order`/`blocked` are per-thread scratch, fully rewritten.
    fn saturate(
        &self,
        rng: &mut Philox,
        order: &mut Vec<u32>,
        blocked: &mut Vec<u8>,
        kept: &mut [bool],
    ) {
        order.clear();
        order.extend_from_slice(&self.allowed_idx);
        rng.shuffle(order);
        blocked.clear();
        blocked.extend_from_slice(&self.blocked_init);
        kept.fill(false);
        let (h, w) = (self.h as i64, self.w as i64);
        for &idx in order.iter() {
            let i = idx as usize;
            if blocked[i] != 0 {
                continue;
            }
            kept[i] = true;
            let (reach, start) = self.discs[self.disc_of[i] as usize];
            let (y, x) = ((i / self.w) as i64, (i % self.w) as i64);
            for (k, &hw) in self.spans[start..=start + 2 * reach].iter().enumerate() {
                let yy = y + k as i64 - reach as i64;
                if hw < 0 || yy < 0 || yy >= h {
                    continue;
                }
                let x0 = (x - i64::from(hw)).max(0);
                let x1 = (x + i64::from(hw)).min(w - 1);
                let row = (yy * w) as usize;
                blocked[row + x0 as usize..=row + x1 as usize].fill(1);
            }
            blocked[i] = 1;
        }
    }
}

#[derive(Default)]
struct Scratch {
    order: Vec<u32>,
    blocked: Vec<u8>,
    picked: Vec<u32>,
}

thread_local! {
    /// Per-thread scratch, reused by every sample the thread draws.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// `f(sample, slab)` for every `h * w` slab of `out`, on scoped threads (inline for one sample).
/// Sample `b` is keyed by its index alone, so the bytes do not depend on the thread count.
fn for_each_sample(
    out: &mut [bool],
    hw: usize,
    f: impl Fn(u64, &mut Scratch, &mut [bool]) + Sync,
) -> Result<(), String> {
    if out.len() == hw {
        // One sample (the per-item loader draw) runs inline and never fixes the thread count.
        SCRATCH.with_borrow_mut(|s| f(0, s, out));
        return Ok(());
    }
    let samples: Vec<u64> = (0..(out.len() / hw.max(1)) as u64).collect();
    scoped_par::try_for_each_slab(out, hw, &samples, |&b, slab| {
        SCRATCH.with_borrow_mut(|s| f(b, s, slab));
        Ok::<(), Error>(())
    })
    .map_err(|e| e.to_string())
}

/// Saturated sets for samples `first_index..first_index + B` into `out` (`B * h * w`).
pub fn saturate_batch_into(
    g: &Geometry,
    seed: u64,
    first_index: u64,
    out: &mut [bool],
) -> Result<(), String> {
    for_each_sample(out, g.h * g.w, |b, s, kept| {
        let mut rng = Philox::new(seed, ORDER_STREAM, first_index + b);
        g.saturate(&mut rng, &mut s.order, &mut s.blocked, kept);
    })
}

/// The full `_draw_poisson` problem: geometry on `support & !calib` plus the centre region.
pub struct MaskProblem {
    pub geom: Geometry,
    calib_idx: Vec<u32>,
    need: usize,
}

impl MaskProblem {
    pub fn new(
        support: &[bool],
        calib: &[bool],
        (h, w): (usize, usize),
        count: usize,
        radius: f64,
        slope: f64,
    ) -> Result<Self, String> {
        check_params(radius, slope)?;
        if calib.iter().zip(support).any(|(&c, &s)| c && !s) {
            return Err("calib must lie inside support".into());
        }
        let n_calib = calib.iter().filter(|&&c| c).count();
        let n_support = support.iter().filter(|&&s| s).count();
        if count <= n_calib {
            return Err(format!(
                "the {n_calib}-bin calibration region fills the {count}-bin budget; lower center_fraction"
            ));
        }
        if count > n_support {
            return Err(format!(
                "count {count} exceeds the {n_support} supported bins"
            ));
        }
        let allowed: Vec<bool> = support.iter().zip(calib).map(|(&s, &c)| s && !c).collect();
        let calib_idx = (0..h * w).filter(|&i| calib[i]).map(|i| i as u32).collect();
        let geom = Geometry::new(&allowed, h, w, radius, slope);
        Ok(Self {
            geom,
            calib_idx,
            need: count - n_calib,
        })
    }

    fn draw(&self, seed: u64, index: u64, s: &mut Scratch, mask: &mut [bool]) -> u32 {
        let g = &self.geom;
        g.saturate(
            &mut Philox::new(seed, ORDER_STREAM, index),
            &mut s.order,
            &mut s.blocked,
            mask,
        );
        let mut rng = Philox::new(seed, TRIM_STREAM, index);
        s.picked.clear();
        s.picked
            .extend(g.allowed_idx.iter().copied().filter(|&i| mask[i as usize]));
        let mut topup = 0;
        if s.picked.len() < self.need {
            // `order` is free again: reuse it for the spare bins.
            s.order.clear();
            s.order
                .extend(g.allowed_idx.iter().copied().filter(|&i| !mask[i as usize]));
            topup = self.need - s.picked.len();
            rng.choose_front(&mut s.order, topup);
            s.picked.extend_from_slice(&s.order[..topup]);
        } else {
            rng.choose_front(&mut s.picked, self.need);
        }
        mask.fill(false);
        for &i in self.calib_idx.iter().chain(&s.picked[..self.need]) {
            mask[i as usize] = true;
        }
        topup as u32
    }
}

/// Masks for samples `first_index..first_index + B`; `topups[b]` counts the bins added
/// uniformly because sample `b`'s saturated set was short.
pub fn draw_batch_into(
    p: &MaskProblem,
    seed: u64,
    first_index: u64,
    out: &mut [bool],
    topups: &mut [u32],
) -> Result<(), String> {
    let counts: Vec<AtomicU32> = topups.iter().map(|_| AtomicU32::new(0)).collect();
    for_each_sample(out, p.geom.h * p.geom.w, |b, s, mask| {
        let t = p.draw(seed, first_index + b, s, mask);
        counts[b as usize].store(t, Ordering::Relaxed);
    })?;
    for (t, c) in topups.iter_mut().zip(counts) {
        *t = c.into_inner();
    }
    Ok(())
}

/// Largest radius (14 bisection steps on `[0, max(h, w)]`) whose saturated set holds `need` bins.
pub fn bisect_radius(allowed: &[bool], h: usize, w: usize, need: usize, slope: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, h.max(w) as f64);
    let mut s = Scratch::default();
    let mut kept = vec![false; h * w];
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        let g = Geometry::new(allowed, h, w, mid, slope);
        g.saturate(
            &mut Philox::new(BISECT_SEED, ORDER_STREAM, 0),
            &mut s.order,
            &mut s.blocked,
            &mut kept,
        );
        if kept.iter().filter(|&&k| k).count() >= need {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[cfg(test)]
#[path = "poisson_tests.rs"]
mod tests;
