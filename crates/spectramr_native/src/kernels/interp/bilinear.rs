//! `torch.nn.functional.interpolate(x, (Ho, Wo), mode="bilinear" | "nearest")` on CPU for one
//! channel per plane (`x` `[N, 1, H, W]`, an output size, no `scale_factor`, no antialias),
//! float32 or float64; nearest is an index table, so it moves any element by bytes. Source:
//! torch 2.13.0 (`cf30153`), `aten/src/ATen/native/UpSample.h` and `cpu/UpSampleKernel.cpp`.
//!
//! Coordinates ([`area_scale`], [`area_source`], shared with [`super::bicubic`]): scale
//! `(n_in - 1) / (n_out - 1)` (align_corners, 0 for one output) or `n_in / n_out` in the element
//! type; source `s i` or `s (i + 0.5) - 0.5`, clamped at 0 for linear. `i0 = min(floorf(r),
//! n_in - 1)` (`floorf` rounds a double to float first), `λ1 = clamp(r - i0, 0, 1)`,
//! `λ0 = 1 - λ1`, `i1 = i0 + [i0 < n_in - 1]`; an axis whose size does not change is `(i, i, 1, 0)`.
//!
//! Two kernels, chosen as `upsample_bilinear2d_kernel_impl_float` does for one channel:
//! `Ho + Wo <= 128` runs `upsample_linear_channels_last`'s scalar tail,
//! `v00 w00 + v01 w01 + v10 w10 + v11 w11` with `wyx = λy λx`; otherwise
//! `InterpolateNonSeparable<2, .., 2>`, `(v00 μ0 + v01 μ1) λ0 + (v10 μ0 + v11 μ1) λ1`. torch's
//! AVX2 and AVX-512 builds contract the source index and the sums as `fma(a, wa, b wb)` then
//! `fma(v, w, acc)`: found by testing every placement against torch under
//! `ATEN_CPU_CAPABILITY=avx2/avx512` (its unfused `default` build matches the written order) and
//! reproduced with `mul_add`. Nearest: `Ho + Wo <= 128` takes `nearest_idx` (identity, `i >> 1`
//! at exactly twice the size, else `floorf(i * float(n_in / n_out))`); otherwise
//! `floorf(i * scale)` with the scale in the element's math type.
//!
//! Equivalence: bitwise against torch's AVX2/AVX-512 kernels (tested). Zero-weight taps are
//! multiplied, so `inf` and NaN spread as torch's. Parallel over planes, bitwise independent of
//! the thread count. Peak memory: `dst` plus the two axes' tap tables.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_run;
use multiversion::multiversion;
use std::ops::{Add, Div, Mul, Sub};

/// The two element types of the bilinear kernel, with torch's `floorf` index rule.
pub trait Lerp:
    Copy
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    fn of(v: usize) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
    /// `static_cast<int64_t>(floorf(self))`.
    fn floorf(self) -> i64;
}

macro_rules! lerp {
    ($t:ty, $floor:expr) => {
        impl Lerp for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            fn of(v: usize) -> Self {
                v as $t
            }
            #[inline(always)]
            fn fma(self, b: Self, c: Self) -> Self {
                self.mul_add(b, c)
            }
            fn floorf(self) -> i64 {
                $floor(self)
            }
        }
    };
}
lerp!(f32, |v: f32| v.floor() as i64);
lerp!(f64, |v: f64| (v as f32).floor() as i64);

/// `area_pixel_compute_scale` with no `scale_factor`.
pub(super) fn area_scale<T: Lerp>(n_in: usize, n_out: usize, align_corners: bool) -> T {
    match (align_corners, n_out > 1) {
        (true, true) => T::of(n_in - 1) / T::of(n_out - 1),
        (true, false) => T::ZERO,
        (false, _) => T::of(n_in) / T::of(n_out),
    }
}

/// `area_pixel_compute_source_index` as torch's FMA builds compute it (no clamp: cubic).
#[inline(always)]
pub(super) fn area_source<T: Lerp>(scale: T, i: usize, align_corners: bool) -> T {
    if align_corners {
        scale * T::of(i)
    } else {
        scale.fma(T::of(i) + T::HALF, T::ZERO - T::HALF)
    }
}

/// One output index's `(i0, i1, λ0, λ1)` along an axis.
type Tap<T> = (usize, usize, T, T);

fn linear_taps<T: Lerp>(n_in: usize, n_out: usize, align_corners: bool) -> Vec<Tap<T>> {
    let scale = area_scale::<T>(n_in, n_out, align_corners);
    let last = n_in as i64 - 1;
    (0..n_out)
        .map(|i| {
            if n_in == n_out {
                return (i, i, T::ONE, T::ZERO);
            }
            let r = area_source(scale, i, align_corners);
            let r = if !align_corners && r < T::ZERO {
                T::ZERO
            } else {
                r
            };
            // r >= 0 here (clamped, or s i with s >= 0), so the floor is a valid index.
            let i0 = r.floorf().clamp(0, last) as usize;
            let d = r - T::of(i0);
            let l1 = if d < T::ZERO {
                T::ZERO
            } else if d > T::ONE {
                T::ONE
            } else {
                d
            };
            (i0, i0 + usize::from((i0 as i64) < last), T::ONE - l1, l1)
        })
        .collect()
}

/// torch's index per output along an axis for `mode="nearest"`; `small` is `Ho + Wo <= 128`,
/// `double` a float64 element (the generic kernel's scale is then a double).
pub fn nearest_taps(n_in: usize, n_out: usize, small: bool, double: bool) -> Vec<usize> {
    let last = n_in.saturating_sub(1) as i64;
    let f = |i: usize| -> usize {
        let r = if small {
            if n_out == n_in {
                return i;
            }
            if n_out == 2 * n_in {
                return i >> 1;
            }
            (i as f32 * area_scale::<f32>(n_in, n_out, false)).floorf()
        } else if double {
            area_source(area_scale::<f64>(n_in, n_out, false), i, true).floorf()
        } else {
            area_source(area_scale::<f32>(n_in, n_out, false), i, true).floorf()
        };
        r.min(last).max(0) as usize
    };
    (0..n_out).map(f).collect()
}

/// torch's size check of `upsample_2d_common_check`.
pub fn check_sizes([h, w]: [usize; 2], [ho, wo]: [usize; 2]) -> Result<()> {
    if h == 0 || w == 0 || ho == 0 || wo == 0 {
        return Err(Error::Runtime(format!(
            "Input and output sizes should be greater than 0, but got input (H: {h}, W: {w}) \
             output (H: {ho}, W: {wo})"
        )));
    }
    Ok(())
}

#[multiversion(targets("x86_64+avx512f+avx512vl+fma", "x86_64+avx2+fma"))]
fn plane<T: Lerp>(v: &[T], w: usize, o: &mut [T], ty: &[Tap<T>], tx: &[Tap<T>], small: bool) {
    for (row, &(y0, y1, a0, a1)) in o.chunks_exact_mut(tx.len()).zip(ty) {
        let (r0, r1) = (&v[y0 * w..][..w], &v[y1 * w..][..w]);
        for (out, &(x0, x1, b0, b1)) in row.iter_mut().zip(tx) {
            let (v00, v01, v10, v11) = (r0[x0], r0[x1], r1[x0], r1[x1]);
            *out = if small {
                let acc = v00.fma(a0 * b0, v01 * (a0 * b1));
                v11.fma(a1 * b1, v10.fma(a1 * b0, acc))
            } else {
                let t0 = v00.fma(b0, v01 * b1);
                let t1 = v10.fma(b0, v11 * b1);
                t0.fma(a0, t1 * a1)
            };
        }
    }
}

/// `dst[p] = interpolate(src[p], (Ho, Wo), "bilinear", align_corners)` for every `h x w` plane
/// `p` of `src` (`planes * h * w`), `dst` `planes * Ho * Wo`.
pub fn bilinear<T: Lerp>(
    src: &[T],
    [planes, h, w]: [usize; 3],
    [ho, wo]: [usize; 2],
    dst: &mut [T],
    align_corners: bool,
    threads: usize,
) -> Result<()> {
    check_sizes([h, w], [ho, wo])?;
    if src.len() != planes * h * w || dst.len() != planes * ho * wo {
        return Err(Error::Value(format!(
            "bilinear: src {} for [{planes}, {h}, {w}], dst {} for [{planes}, {ho}, {wo}]",
            src.len(),
            dst.len()
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    let (ty, tx) = (
        linear_taps::<T>(h, ho, align_corners),
        linear_taps::<T>(w, wo, align_corners),
    );
    let small = ho + wo <= 128;
    try_for_each_run(dst, ho * wo, threads, |first, run| -> Result<()> {
        for (k, o) in run.chunks_exact_mut(ho * wo).enumerate() {
            plane(&src[(first + k) * h * w..][..h * w], w, o, &ty, &tx, small);
        }
        Ok(())
    })
}
