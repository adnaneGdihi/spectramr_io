//! `torch.nn.functional.interpolate(x, size, mode="area")` on CPU: adaptive average pooling of
//! 1, 2 or 3 spatial dims (float32 or float64), as `quality_descriptors.resample_to_spacing`
//! downsamples a slice stack. A 1-D or 2-D plane is a 3-D one with extent-1 leading axes.
//!
//! Per axis, output `o` of `n_out` averages input `[floor(o n_in / n_out), ceil((o + 1) n_in /
//! n_out))` (integer arithmetic, so windows overlap when the ratio is not an integer). The value
//! is torch's `cpu_adaptive_avg_pool`: the window summed from zero in `(z, y, x)` order, then
//! divided by `kz`, `ky` and `kx` in turn (a divide by 1 is exact, so the lower ranks agree).
//! No fused or reassociated operation is used, so the result is bitwise torch's; the device kernel
//! (`backend/cuda/area`) does the same operation by operation and agrees with this one bit for bit.
//!
//! Exception: when every output extent is 1 torch calls `mean`, whose reduction order differs from
//! the sequential sum; this kernel then differs from torch by the usual summation error.
//!
//! Parallel over output rows `(plane, z)`; bitwise independent of the thread count. Peak memory:
//! `dst` plus the three axes' window tables.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::math::Real;
use super::super::math::canon::canon;

/// `[start, end)` of every output index along an axis of `n_in` inputs.
pub fn windows(n_in: usize, n_out: usize) -> Vec<(usize, usize)> {
    (0..n_out)
        .map(|o| (o * n_in / n_out, ((o + 1) * n_in).div_ceil(n_out)))
        .collect()
}

/// `dst[p] = interpolate(src[p], (Zo, Yo, Xo), "area")` for every `z x y x x` volume `p` of `src`
/// (`planes * z * y * x`), `dst` `planes * Zo * Yo * Xo`.
pub fn area<T: Real>(
    src: &[T],
    [planes, z, y, x]: [usize; 4],
    [zo, yo, xo]: [usize; 3],
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    if src.len() != planes * z * y * x || dst.len() != planes * zo * yo * xo {
        return Err(Error::Value(format!(
            "area: src {} for [{planes}, {z}, {y}, {x}], dst {} for [{planes}, {zo}, {yo}, {xo}]",
            src.len(),
            dst.len()
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    if z * y * x == 0 {
        return Err(Error::Value("area: an empty input volume".into()));
    }
    let (wz, wy, wx) = (windows(z, zo), windows(y, yo), windows(x, xo));
    let t = threads_for(planes * z * y * x * size_of::<T>(), threads);
    try_for_each_run(dst, yo * xo, t, |first, run| -> Result<()> {
        for (r, row) in run.chunks_exact_mut(yo * xo).enumerate() {
            let (p, oz) = ((first + r) / zo, (first + r) % zo);
            let vol = &src[p * z * y * x..][..z * y * x];
            let (z0, z1) = wz[oz];
            let kz = T::from_f64((z1 - z0) as f64);
            for (oy, orow) in row.chunks_exact_mut(xo).enumerate() {
                let (y0, y1) = wy[oy];
                let ky = T::from_f64((y1 - y0) as f64);
                for (o, &(x0, x1)) in orow.iter_mut().zip(&wx) {
                    let mut s = T::ZERO;
                    for iz in z0..z1 {
                        for iy in y0..y1 {
                            for &v in &vol[(iz * y + iy) * x + x0..(iz * y + iy) * x + x1] {
                                s = s + v;
                            }
                        }
                    }
                    *o = canon(s / kz / ky / T::from_f64((x1 - x0) as f64));
                }
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_overlap_at_a_fractional_ratio() {
        assert_eq!(windows(5, 2), vec![(0, 3), (2, 5)]);
        assert_eq!(windows(6, 3), vec![(0, 2), (2, 4), (4, 6)]);
        assert_eq!(
            windows(7, 7),
            (0..7).map(|i| (i, i + 1)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_2x2_mean_and_the_thread_count_does_not_move_a_bit() {
        let src: Vec<f32> = (0..2 * 4 * 6).map(|v| (v as f32).sin()).collect();
        let mut a = vec![0f32; 2 * 2 * 3];
        area(&src, [2, 1, 4, 6], [1, 2, 3], &mut a, 1).unwrap();
        let want = (src[0] + src[1] + src[6] + src[7]) / 1.0 / 2.0 / 2.0;
        assert_eq!(a[0].to_bits(), want.to_bits());
        let mut b = vec![0f32; a.len()];
        area(&src, [2, 1, 4, 6], [1, 2, 3], &mut b, 4).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn a_wrong_buffer_and_an_empty_input_raise() {
        let mut d = vec![0f64; 4];
        assert!(area(&[0f64; 5], [1, 1, 2, 2], [1, 2, 2], &mut d, 1).is_err());
        assert!(area(&[], [1, 0, 2, 2], [1, 2, 2], &mut d, 1).is_err());
    }
}
