//! What [`super::Smooth`] hands to the separation of water and fat, and what that leaves of the
//! echoes; `backend/cuda/solvers/qmri_smooth.cu` holds the same arithmetic.

use super::smooth::Echoes;
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use num_complex::Complex64;
use std::f64::consts::TAU;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);

pub fn guess(s: &CpuSpace, h_w: usize, field: &[C32], start: &mut [C32]) -> Result<()> {
    same("start", start.len(), 2 * field.len())?;
    s.each(start, |i, at, chunk| {
        for (k, o) in chunk.iter_mut().enumerate() {
            let v = at + k - 2 * i * h_w;
            *o = match v < h_w {
                true if field[i * h_w + v].im != 0.0 => C32::new(field[i * h_w + v].re, 0.0),
                true => C32::new(f32::NAN, 0.0),
                false => C32::default(),
            };
        }
    })
}

/// The root of `sum_e |s_e - model|^2` at the maps `(water, fat, fraction, f, R2*, valid)`; a voxel
/// that left `limits` = `(Hz from the start, 1/ms)` is not valid.
pub fn settle(
    s: &CpuSpace,
    job: &Echoes,
    (t, a): (&[f64], &[f64]),
    limits: [f64; 2],
    (y, start): (&[C32], &[C32]),
    (maps, out): (&mut [C32], &mut [C32]),
) -> Result<()> {
    let hw = job.h_w();
    same("series", s.per_item(y.len())?, job.e * hw)?;
    same("start", s.per_item(start.len())?, 2 * hw)?;
    same("maps", s.per_item(maps.len())?, 6 * hw)?;
    let wide = |z: C32| Complex64::new(f64::from(z.re), f64::from(z.im));
    let from = &*maps;
    s.pixels((1, hw), out, 16 * job.e, |i, v, out| {
        let map = |k: usize| from[(6 * i + k) * hw + v];
        let (f, rate) = (f64::from(map(3).re), f64::from(map(4).re));
        let moved = (f - f64::from(start[2 * i * hw + v].re)).abs();
        let ok = map(5).re == 1.0 && moved <= limits[0] && rate <= limits[1];
        let mut left = if ok { 0.0 } else { f64::NAN };
        for (e, &t) in t.iter().enumerate() {
            let fat = wide(map(1)) * Complex64::new(a[2 * e], a[2 * e + 1]);
            let turn = Complex64::from_polar((-1e3 * rate * t).exp(), TAU * f * t);
            left += (wide(y[(i * job.e + e) * hw + v]) - (wide(map(0)) + fat) * turn).norm_sqr();
        }
        out[0] = C32::new(left.sqrt() as f32, 0.0);
    })?;
    s.each(maps, |i, at, chunk| {
        for (k, m) in chunk.iter_mut().enumerate() {
            let v = at + k - 6 * i * hw;
            if out[i * hw + v % hw].re.is_nan() {
                *m = if v / hw == 5 { C32::default() } else { NAN };
            }
        }
    })
}
