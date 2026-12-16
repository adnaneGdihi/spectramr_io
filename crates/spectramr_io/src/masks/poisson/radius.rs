//! Radius bisection on a fixed SeqPhilox stream.

use super::sampler::{Geometry, ORDER_STREAM, Scratch};
use crate::kernels::philox::SeqPhilox;

/// Fixed key of the bisection draw, so the radius is a pure function of its arguments.
const BISECT_SEED: u64 = 0x5EED_0FD1_5C00;
const BISECTION_STEPS: usize = 14;

/// Largest radius (14 bisection steps on `[0, max(h, w)]`) whose saturated set holds `need` bins.
pub fn bisect_radius(allowed: &[bool], h: usize, w: usize, need: usize, slope: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, h.max(w) as f64);
    let mut s = Scratch::default();
    let mut kept = vec![false; h * w];
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        let g = Geometry::new(allowed, h, w, mid, slope);
        g.saturate(
            &mut SeqPhilox::new(BISECT_SEED, ORDER_STREAM, 0),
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
