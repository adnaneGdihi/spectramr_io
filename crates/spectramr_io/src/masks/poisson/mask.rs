//! The `_draw_poisson` problem: Poisson-disc set on `support & !calib`, trimmed or topped up
//! to the budget, with the calibration region always sampled.

use super::sampler::{Geometry, ORDER_STREAM, Scratch, TRIM_STREAM, check_params};
use crate::kernels::philox::SeqPhilox;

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

    pub(super) fn draw(&self, seed: u64, index: u64, s: &mut Scratch, mask: &mut [bool]) -> u32 {
        let g = &self.geom;
        g.saturate(
            &mut SeqPhilox::new(seed, ORDER_STREAM, index),
            &mut s.order,
            &mut s.blocked,
            mask,
        );
        let mut rng = SeqPhilox::new(seed, TRIM_STREAM, index);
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
