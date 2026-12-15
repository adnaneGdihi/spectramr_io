//! Distance-rule core: the per-bin disc table and one saturated set (random sequential
//! adsorption). Shared by the batch driver, the mask problem and the radius bisection.

use crate::kernels::philox::SeqPhilox;

pub(super) const ORDER_STREAM: u32 = 0;
pub(super) const TRIM_STREAM: u32 = 1;

/// The per-bin disc table shared by every sample of a batch (read-only).
pub struct Geometry {
    pub h: usize,
    pub w: usize,
    pub(super) allowed_idx: Vec<u32>,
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
pub(super) fn half_width(q: i64, dy: i64) -> i64 {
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
        let (row_cap, col_cap) = ((h as i64 - 1).max(0), (w as i64 - 1).max(0));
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
    pub(super) fn saturate(
        &self,
        rng: &mut SeqPhilox,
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
pub(super) struct Scratch {
    pub(super) order: Vec<u32>,
    pub(super) blocked: Vec<u8>,
    pub(super) picked: Vec<u32>,
}
