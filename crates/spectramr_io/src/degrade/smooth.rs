//! `blocks/volume_fields.py::smooth_random_field` on a one-slice slab (`D = 1`), the one owner of
//! that field here: per sample `Σ_m cos(π (fz z + fy y + fx x) + φ_m)` over `n_modes` modes on
//! the normalised grid `2 centred_freqs(n)` (`z = 0` on a slice), `(fz, fy, fx) = (2 u - 1)
//! max_cycles` and `φ = 2π u` from the mode's four uniforms, scaled to unit peak (`_unit_peak`,
//! floored at the float32 `tiny`). Every step in the owner's float32 order (a Python scalar is a
//! float32 factor); `cos` is libm against SLEEF.

use super::super::core::error::Result;
use super::super::kernels::math::elementwise::try_for_chunks;
use super::super::kernels::select::peak_abs;
use super::grid::unit_axis;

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
    let mut f = vec![0f32; h * w];
    try_for_chunks(&mut f, threads, |start, piece| {
        for (i, v) in (start..).zip(piece.iter_mut()) {
            let (y, x) = (ys[i / w], xs[i % w]);
            for &[fz, fy, fx, phase] in &modes {
                let arg = pi * ((fz * 0.0 + fy * y) + fx * x);
                *v += (arg + phase).cos();
            }
        }
        Ok(())
    })?;
    let top = peak_abs(&f, |v| v, f32::MIN_POSITIVE);
    f.iter_mut().for_each(|v| *v /= top);
    Ok(f)
}
