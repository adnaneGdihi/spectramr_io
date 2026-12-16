//! Power-iteration coil sensitivity maps: `coil_sensitivity.estimate_csm_power_iter(kspace, C,
//! kernel_size, num_iter, seed)` for `(B, C, H, W)` k-space (DC at the centre), batched over the
//! slices `B`. The device path (`backend::cuda::power_iter`) runs the same steps in the same order.
//!
//! The owner's algorithm, step for step:
//! 1. `x = ifft2c(kspace)` (`kernels::fft`, the library's one centred FFT).
//! 2. A start `v0` of shape `(B, 1, H, W, C)` from `torch.randn(..., generator=manual_seed(seed))`
//!    on the CPU ([`start`], `rng::torch_normal`, bitwise to torch), divided per pixel by its coil
//!    norm plus `1e-8`.
//! 3. `num_iter` times: `inner = sum_c conj(x_c) v_c` per pixel; `s` = `inner` box-filtered with
//!    zero padding, a `k x k` window covering rows and columns `i - k/2 .. i - k/2 + k - 1` (the
//!    owner's `conv2d(padding=k//2)` trimmed to `H x W`, for even and odd `k`); then
//!    `v_c = x_c s / (||x s|| + 1e-8)`.
//! 4. The maps are the last `v`, as `(B, C, H, W)`; `num_iter = 0` returns the start.
//!
//! The box is `kernels::conv::correlate1d` (scipy's `correlate1d`, constant 0, weights `1/k`) along
//! the columns and then the rows of the real and imaginary planes: scipy's centre `k/2` is the
//! owner's window for both parities. It sums in float64 with float32 intermediates, where the
//! owner's `conv2d` sums `k^2` float32 products, so the two differ by rounding. The per-pixel steps
//! sum the coils in order with no fused multiply-add, which the device kernels mirror exactly.
//!
//! The owner fixes no phase: each map carries the per-pixel phase that `num_iter` smoothing steps
//! leave from the seeded start, so only the same start reproduces it (the draw is bitwise; the
//! owner on CUDA draws from torch's CUDA generator instead, a different start). Parity: allclose
//! to the owner on CPU; the gauge-invariant part (`x / |x|` up to `eps`) to rounding.
//!
//! Peak memory: `x` (the input's size), the two-plane field `2 B H W` reals, and per thread three
//! `H W` scratch rows.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::conv::{ExtendMode, correlate1d_threads};
use super::super::kernels::fft::{Dir, FftReal, fft2c_into};
use super::super::kernels::math::Real;
use super::super::rng::torch_normal::TorchRandn;
use num_complex::Complex;

/// The owner's floor in both normalisations (`+ 1e-8`).
pub const EPS: f64 = 1e-8;

/// The owner's keywords of the same names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerIter {
    pub kernel_size: usize,
    pub num_iter: usize,
}

/// Checks `(B, C, H, W)` and the settings: every extent at least 1, `kernel_size >= 1`; returns
/// the element count. The device path takes its checks from here.
pub fn check(shape: [usize; 4], p: &PowerIter) -> Result<usize> {
    if shape.contains(&0) {
        return Err(Error::Value(format!(
            "power-iteration maps need a non-empty (B, C, H, W) k-space, got {shape:?}"
        )));
    }
    if p.kernel_size == 0 {
        return Err(Error::Value("kernel_size must be at least 1".into()));
    }
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Overflow(format!("k-space {shape:?} overflows")))
}

/// The owner's normalised start `v0` for `(B, C, H, W)`, laid out `(B, H, W, C)` as it is drawn.
pub fn start<T: Real + TorchRandn>(seed: u64, [b, c, h, w]: [usize; 4]) -> Result<Vec<Complex<T>>> {
    check(
        [b, c, h, w],
        &PowerIter {
            kernel_size: 1,
            num_iter: 0,
        },
    )?;
    let d = T::randn_complex(seed, b * c * h * w)?;
    let eps = T::from_f64(EPS);
    let mut v: Vec<Complex<T>> = d
        .as_chunks::<2>()
        .0
        .iter()
        .map(|z| Complex::new(z[0], z[1]))
        .collect();
    for px in v.chunks_exact_mut(c) {
        let n2 = px
            .iter()
            .fold(T::ZERO, |a, z| a + (z.re * z.re + z.im * z.im));
        let den = n2.sqrt() + eps;
        px.iter_mut()
            .for_each(|z| *z = Complex::new(z.re / den, z.im / den));
    }
    Ok(v)
}

/// `x_c s` of one pixel and coil, as the device computes it.
#[inline(always)]
fn times<T: Real>(x: Complex<T>, sr: T, si: T) -> (T, T) {
    (x.re * sr - x.im * si, x.re * si + x.im * sr)
}

/// One slice's per-pixel denominators `||x s|| + eps` into `den`.
fn denominators<T: Real>(x: &[Complex<T>], sr: &[T], si: &[T], den: &mut [T]) {
    den.fill(T::ZERO);
    for xc in x.chunks_exact(den.len()) {
        for p in 0..den.len() {
            let (vr, vi) = times(xc[p], sr[p], si[p]);
            den[p] = den[p] + (vr * vr + vi * vi);
        }
    }
    let eps = T::from_f64(EPS);
    den.iter_mut().for_each(|d| *d = d.sqrt() + eps);
}

/// One slice: `inner = sum_c conj(x_c) v_c` with `v_c = x_c s / den`, written over `s` in place.
fn step<T: Real>(x: &[Complex<T>], sr: &mut [T], si: &mut [T], scratch: &mut [T]) {
    let hw = sr.len();
    let (den, rest) = scratch.split_at_mut(hw);
    let (ar, ai) = rest.split_at_mut(hw);
    denominators(x, sr, si, den);
    ar.fill(T::ZERO);
    ai.fill(T::ZERO);
    for xc in x.chunks_exact(hw) {
        for p in 0..hw {
            let z = xc[p];
            let (vr, vi) = times(z, sr[p], si[p]);
            let (ur, ui) = (vr / den[p], vi / den[p]);
            ar[p] = ar[p] + (z.re * ur + z.im * ui);
            ai[p] = ai[p] + (z.re * ui - z.im * ur);
        }
    }
    sr.copy_from_slice(ar);
    si.copy_from_slice(ai);
}

/// One slice's maps `v_c = x_c s / den` into `out` `(C, H, W)`.
fn finish<T: Real>(x: &[Complex<T>], sr: &[T], si: &[T], out: &mut [Complex<T>], den: &mut [T]) {
    denominators(x, sr, si, den);
    for (xc, oc) in x.chunks_exact(sr.len()).zip(out.chunks_exact_mut(sr.len())) {
        for p in 0..sr.len() {
            let (vr, vi) = times(xc[p], sr[p], si[p]);
            oc[p] = Complex::new(vr / den[p], vi / den[p]);
        }
    }
}

/// One slice's first `inner = sum_c conj(x_c) v0_c`, `v0` laid out `(H, W, C)`.
fn first<T: Real>(x: &[Complex<T>], v0: &[Complex<T>], sr: &mut [T], si: &mut [T]) {
    let (hw, c) = (sr.len(), v0.len() / sr.len());
    sr.fill(T::ZERO);
    si.fill(T::ZERO);
    for (ci, xc) in x.chunks_exact(hw).enumerate() {
        for p in 0..hw {
            let (z, v) = (xc[p], v0[p * c + ci]);
            sr[p] = sr[p] + (z.re * v.re + z.im * v.im);
            si[p] = si[p] + (z.re * v.im - z.im * v.re);
        }
    }
}

type Slice<'a, T> = (usize, &'a mut [T], &'a mut [T]);

/// `f(b, re_b, im_b)` over the slices of the two-plane field on `t` threads.
fn per_slice<T: Real>(
    field: &mut [T],
    hw: usize,
    t: usize,
    f: impl Fn(Slice<'_, T>) -> Result<()> + Sync,
) -> Result<()> {
    let (re, im) = field.split_at_mut(field.len() / 2);
    let items: Vec<Slice<'_, T>> = re
        .chunks_exact_mut(hw)
        .zip(im.chunks_exact_mut(hw))
        .enumerate()
        .map(|(b, (r, i))| (b, r, i))
        .collect();
    scoped_par::try_for_each_owned(items, t, f)
}

/// The maps of `kspace` `(B, C, H, W)` into `out` (same shape) from the start `v0` `(B, H, W, C)`
/// ([`start`]) on `threads`. Bitwise independent of the thread count.
pub fn power_iter_threads<T: FftReal>(
    kspace: &[Complex<T>],
    shape: [usize; 4],
    v0: &[Complex<T>],
    p: &PowerIter,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let n = check(shape, p)?;
    let [b, c, h, w] = shape;
    let hw = h * w;
    if kspace.len() != n || v0.len() != n || out.len() != n {
        return Err(Error::Value(format!(
            "kspace, start and maps must hold {n} elements for {shape:?}, got {}, {} and {}",
            kspace.len(),
            v0.len(),
            out.len()
        )));
    }
    if p.num_iter == 0 {
        for (vb, ob) in v0.chunks_exact(c * hw).zip(out.chunks_exact_mut(c * hw)) {
            for (px, z) in vb.chunks_exact(c).enumerate() {
                (0..c).for_each(|ci| ob[ci * hw + px] = z[ci]);
            }
        }
        return Ok(());
    }
    let t = scoped_par::threads_for(n * std::mem::size_of::<Complex<T>>(), threads);
    let mut x = vec![Complex::new(T::ZERO, T::ZERO); n];
    fft2c_into(kspace, &mut x, (h, w, 1), Dir::Inverse, t)?;
    let mut field = vec![T::ZERO; 2 * b * hw];
    let slab = c * hw;
    per_slice(&mut field, hw, t, |(bi, sr, si)| {
        first(&x[bi * slab..][..slab], &v0[bi * slab..][..slab], sr, si);
        Ok(())
    })?;
    let weights = vec![1.0 / p.kernel_size as f64; p.kernel_size];
    let planes = [2 * b, h, w];
    for it in 0..p.num_iter {
        for axis in [2, 1] {
            let zero = ExtendMode::Constant(0.0);
            correlate1d_threads(None, &mut field, &planes, axis, &weights, zero, t)?;
        }
        if it + 1 < p.num_iter {
            per_slice(&mut field, hw, t, |(bi, sr, si)| {
                let mut scratch = vec![T::ZERO; 3 * hw];
                step(&x[bi * slab..][..slab], sr, si, &mut scratch);
                Ok(())
            })?;
        }
    }
    let (re, im) = field.split_at(b * hw);
    let items: Vec<(usize, &mut [Complex<T>])> = out.chunks_exact_mut(slab).enumerate().collect();
    scoped_par::try_for_each_owned(items, t, |(bi, ob)| {
        let mut den = vec![T::ZERO; hw];
        let (sr, si) = (&re[bi * hw..][..hw], &im[bi * hw..][..hw]);
        finish(&x[bi * slab..][..slab], sr, si, ob, &mut den);
        Ok::<(), Error>(())
    })
}
