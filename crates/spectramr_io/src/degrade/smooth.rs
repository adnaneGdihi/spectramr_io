//! `blocks/volume_fields.py::smooth_random_field` on a one-slice slab (`D = 1`), the one owner of
//! that field here: per sample `Σ_m cos(π (fz z + fy y + fx x) + φ_m)` over `n_modes` modes on
//! the normalised grid `2 centred_freqs(n)` (`z = 0` on a slice), `(fz, fy, fx) = (2 u - 1)
//! max_cycles` and `φ = 2π u` from the mode's four uniforms, scaled to unit peak (`_unit_peak`,
//! floored at the float32 `tiny`). Each mode's cosine by angle addition in float64 (a column and a
//! row term, through `sincos_f64`, which the device runs too) against SLEEF's `cos` of the float32
//! argument, so within that argument's rounding;
//! the modes and the peak in the owner's float32 order.

use super::super::core::error::Result;
use super::super::kernels::math::elementwise::try_for_chunks;
use super::super::kernels::math::sincos::sincos_f64;
use super::super::kernels::select::peak_abs;
use super::grid::unit_axis;

/// The unit-peak fields of up to 1.5 cycles of every 16 uniforms of `u`, one after another.
pub(super) fn smooth_fields(u: &[f32], h: usize, w: usize, threads: usize) -> Result<Vec<f32>> {
    let mut f = Vec::with_capacity(u.len() / 16 * h * w);
    for r in u.chunks(16) {
        f.extend(smooth_field(r, 1.5, h, w, threads)?);
    }
    Ok(f)
}

/// One sample's field, `H W`, from its `4 n_modes` draws `r` (mode-major, as `per_sample_rand(B,
/// n_modes, 4)`); chunk-parallel over pixels, each summing its modes in mode order.
pub(super) fn smooth_field(
    r: &[f32],
    max_cycles: f32,
    h: usize,
    w: usize,
    threads: usize,
) -> Result<Vec<f32>> {
    let (ys, xs) = (unit_axis(h), unit_axis(w));
    let pi = std::f64::consts::PI as f32;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let modes: Vec<[f32; 4]> = r
        .as_chunks::<4>()
        .0
        .iter()
        .map(|m| {
            [
                (2.0 * m[0] - 1.0) * max_cycles,
                (2.0 * m[1] - 1.0) * max_cycles,
                (2.0 * m[2] - 1.0) * max_cycles,
                two_pi * m[3],
            ]
        })
        .collect();
    // cos(π (fy y + fx x) + φ) by angle addition in float64: per mode a column and a row term.
    let cols: Vec<(f64, f64)> = xs
        .iter()
        .flat_map(|&x| {
            modes
                .iter()
                .map(move |m| sincos_f64(f64::from(pi) * (f64::from(m[2]) * f64::from(x))))
        })
        .collect();
    let k = modes.len();
    let mut f = vec![0f32; h * w];
    try_for_chunks(&mut f, threads, |start, piece| {
        let mut row_of = usize::MAX;
        let mut rows = vec![(0f64, 0f64); k];
        for (i, v) in (start..).zip(piece.iter_mut()) {
            if i / w != row_of {
                row_of = i / w;
                let y = f64::from(ys[row_of]);
                for (r, m) in rows.iter_mut().zip(&modes) {
                    *r = sincos_f64(f64::from(pi) * (f64::from(m[1]) * y) + f64::from(m[3]));
                }
            }
            let c = &cols[(i % w) * k..][..k];
            for (&(sa, ca), &(sb, cb)) in c.iter().zip(&rows) {
                *v += (ca * cb - sa * sb) as f32;
            }
        }
        Ok(())
    })?;
    let top = peak_abs(&f, |v| v, f32::MIN_POSITIVE);
    f.iter_mut().for_each(|v| *v /= top);
    Ok(f)
}
