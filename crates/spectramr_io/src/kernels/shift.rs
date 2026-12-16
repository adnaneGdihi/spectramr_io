//! Translation by a phase ramp on the centred k-space grid (the shift theorem), on the centred FFT
//! of `kernels::fft`. The library's one owner of `fft_ops.centred_freqs` and of the float32
//! `exp(i phi)` the degradations build their ramps from.
//!
//! - [`centred_freqs`]: `(i - n // 2) / n` in `T`, cycles per pixel with DC at `n // 2`.
//! - [`shift_kspace`] (`m4raw_registration.shift_kspace`): each `(H, W)` plane of centred k-space
//!   times `exp(-2 pi i (ky dy + kx dx))`. The ramp is the owner's complex128 one (`ky dy + kx dx`
//!   in float64, times `-2 pi`, `cos` and `sin` in float64) rounded to `T` once, as its
//!   `.to(kspace.dtype)`; a `(0, 0)` shift leaves the planes as they are.
//! - [`fourier_shift`] (`subpixel_registration.fourier_shift`, 2-D): `(H, W)` image planes, each
//!   translated by its own `(dy, dx)` pixels: centred FFT, the owner's float32 ramp (the phase
//!   summed in float32, times `-2 pi` rounded to float32, [`cis`]), centred inverse FFT.
//!
//! Equivalence: `shift_kspace`'s ramp is the owner's exactly where its `cos`/`sin` are glibc's
//! (torch's complex128 `exp` is `std::exp`), and its multiply within 2 ulp of torch's (unfused
//! vector body, contracted scalar tail); `fourier_shift` is allclose, since torch's float32
//! `cos`/`sin` are SLEEF (1 ulp) and its FFT is pocketfft (bound and golden in
//! `native/tests/test_shift.py`). Peak memory: in place, plus one `H x W` ramp per distinct shift
//! and the FFT scratch. Planes run on `threads` through the FFT; the ramp multiply is per plane.

use super::super::core::error::{Error, Result};
use super::fft::{Conv, Dir, FftReal, transform_threads};
use super::math::Real;
use num_complex::Complex;

/// `(i - n // 2) / n` for `i < n`, in `T` (torch's `centred_freqs` in that dtype).
pub fn centred_freqs<T: Real>(n: usize) -> Vec<T> {
    let (dc, nf) = (T::from_f64((n / 2) as f64), T::from_f64(n as f64));
    (0..n).map(|i| (T::from_f64(i as f64) - dc) / nf).collect()
}

/// `exp(i phi)` as torch's `exp` of an imaginary float32: `(cos, sin)`.
#[inline]
pub fn cis(phi: f32) -> Complex<f32> {
    let (s, c) = phi.sin_cos();
    Complex::new(c, s)
}

/// The last shift's ramp, reused while consecutive planes share it.
type Ramp<T> = ((f32, f32), Vec<Complex<T>>);

/// `a * b` as `num_complex` multiplies (`re = ac - bd`, `im = ad + bc`), on [`Real`].
#[inline(always)]
pub(crate) fn mul<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn planes_of<T>(buf: &[Complex<T>], h: usize, w: usize) -> Result<usize> {
    let plane = h * w;
    if plane == 0 || !buf.len().is_multiple_of(plane) {
        return Err(Error::Value(format!(
            "{} values are not whole {h} x {w} planes",
            buf.len()
        )));
    }
    Ok(buf.len() / plane)
}

/// The `(H, W)` ramp `exp(-2 pi i (ky dy + kx dx))` of [`shift_kspace`], rounded to `T` once.
pub fn shift_ramp<T: Real>((h, w): (usize, usize), dy: f64, dx: f64) -> Vec<Complex<T>> {
    let (ky, kx) = (centred_freqs::<f64>(h), centred_freqs::<f64>(w));
    let two_pi = -2.0 * std::f64::consts::PI;
    ky.iter()
        .flat_map(|fy| kx.iter().map(move |fx| two_pi * (fy * dy + fx * dx)))
        .map(|phi| Complex::new(T::from_f64(phi.cos()), T::from_f64(phi.sin())))
        .collect()
}

/// `m4raw_registration.shift_kspace` on every `(H, W)` plane of `k`.
pub fn shift_kspace<T: Real>(
    k: &mut [Complex<T>],
    (h, w): (usize, usize),
    dy: f64,
    dx: f64,
) -> Result<()> {
    planes_of(k, h, w)?;
    if dy == 0.0 && dx == 0.0 {
        return Ok(());
    }
    let ramp = shift_ramp::<T>((h, w), dy, dx);
    for plane in k.chunks_exact_mut(h * w) {
        for (z, r) in plane.iter_mut().zip(&ramp) {
            *z = mul(*z, *r);
        }
    }
    Ok(())
}

/// The float32 ramp of `fourier_shift` for one `(dy, dx)`, in `T`.
fn float_ramp<T: Real>(fy: &[f32], fx: &[f32], (dy, dx): (f32, f32)) -> Vec<Complex<T>> {
    let two_pi = (-2.0 * std::f64::consts::PI) as f32;
    fy.iter()
        .flat_map(|y| fx.iter().map(move |x| two_pi * ((0.0 + y * dy) + x * dx)))
        .map(|phi| {
            let z = cis(phi);
            Complex::new(T::from_f64(z.re.into()), T::from_f64(z.im.into()))
        })
        .collect()
}

/// `fourier_shift` of the `(H, W)` image planes of `x`, plane `p` moved by `shifts[p]` pixels.
pub fn fourier_shift<T: FftReal + Real>(
    x: &mut [Complex<T>],
    (h, w): (usize, usize),
    shifts: &[(f32, f32)],
    threads: usize,
) -> Result<()> {
    let n = planes_of(x, h, w)?;
    if shifts.len() != n {
        return Err(Error::Value(format!(
            "{} shifts for {n} planes",
            shifts.len()
        )));
    }
    let shape = [n, h, w];
    transform_threads(
        None,
        x,
        &shape,
        &[1, 2],
        Dir::Forward,
        Conv::Centred,
        threads,
    )?;
    let (fy, fx) = (centred_freqs::<f32>(h), centred_freqs::<f32>(w));
    let mut ramp: Option<Ramp<T>> = None;
    for (plane, &s) in x.chunks_exact_mut(h * w).zip(shifts) {
        let same =
            |at: &(f32, f32)| at.0.to_bits() == s.0.to_bits() && at.1.to_bits() == s.1.to_bits();
        if !ramp.as_ref().is_some_and(|(at, _)| same(at)) {
            ramp = Some((s, float_ramp(&fy, &fx, s)));
        }
        let r = &ramp.as_ref().expect("set above").1;
        for (z, m) in plane.iter_mut().zip(r) {
            *z = mul(*z, *m);
        }
    }
    transform_threads(
        None,
        x,
        &shape,
        &[1, 2],
        Dir::Inverse,
        Conv::Centred,
        threads,
    )
}

#[cfg(test)]
mod tests {
    use super::{centred_freqs, fourier_shift, shift_kspace};
    use num_complex::Complex;

    fn plane(h: usize, w: usize) -> Vec<Complex<f64>> {
        (0..h * w)
            .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect()
    }

    #[test]
    fn centred_freqs_have_dc_at_the_centre() {
        assert_eq!(centred_freqs::<f32>(4), vec![-0.5, -0.25, 0.0, 0.25]);
        assert_eq!(centred_freqs::<f64>(5)[2], 0.0);
    }

    #[test]
    fn a_zero_shift_leaves_kspace_bitwise() {
        let mut k = plane(6, 5);
        let want = k.clone();
        shift_kspace(&mut k, (6, 5), 0.0, 0.0).unwrap();
        assert_eq!(k, want);
    }

    #[test]
    fn a_whole_pixel_fourier_shift_is_a_circular_roll() {
        let (h, w) = (8, 6);
        let x = plane(h, w);
        let mut y = x.clone();
        fourier_shift(&mut y, (h, w), &[(2.0, -1.0)], 1).unwrap();
        for r in 0..h {
            for c in 0..w {
                let src = x[((r + h - 2) % h) * w + (c + 1) % w];
                assert!(
                    crate::kernels::math::exact::cabs(y[r * w + c] - src) < 1e-5,
                    "({r}, {c})"
                );
            }
        }
    }

    #[test]
    fn the_shift_count_must_match_the_planes() {
        let mut y = plane(4, 4);
        assert!(fourier_shift(&mut y, (4, 4), &[], 1).is_err());
        assert!(shift_kspace(&mut y, (4, 3), 0.5, 0.0).is_err());
    }
}
