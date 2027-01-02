//! `Ghosting` and `Spike` of `data/volumes/{ghosting,spike}.py` (their default `fft` kernel) on
//! real `(C, X, Y, Z)` float32 / float64 volumes, over `kernels::fft`'s centred convention (the
//! owner's `fftnc`/`ifftnc`, complex64 for float32 and complex128 for float64).
//!
//! Ghosting scales every `num_ghosts`-th k-space plane along `axis` by `1 - intensity`, except the
//! restored centre planes; Spike adds `max|K| * intensity * ramp[i, j, k]` at each spike (the max
//! re-read after each one), `ramp` torchio's complex64 phase of `fourier.py::_ramp`. The result is
//! the real part of the inverse. Equivalence: allclose (the FFT is rustfft's, not pocketfft's).

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Conv, Dir, FftReal, transform_threads};
use super::super::kernels::math::Real;
use num_complex::Complex;

fn spectrum<T: FftReal + Real>(
    x: &[T],
    shape: [usize; 4],
    threads: usize,
) -> Result<Vec<Complex<T>>> {
    if x.len() != shape.iter().product::<usize>() {
        return Err(Error::Value(format!(
            "{} voxels for shape {shape:?}",
            x.len()
        )));
    }
    let mut k: Vec<Complex<T>> = Vec::with_capacity(x.len());
    let t = scoped_par::threads_for(x.len() * std::mem::size_of::<Complex<T>>(), threads);
    let spare = &mut k.spare_capacity_mut()[..x.len()];
    scoped_par::for_each_run(spare, 1, t, |first, run| {
        for (o, &v) in run.iter_mut().zip(&x[first..]) {
            o.write(Complex::new(v, <T as Real>::ZERO));
        }
    });
    // SAFETY: the runs above cover the first `x.len()` slots, and each writes all of its own.
    unsafe { k.set_len(x.len()) };
    transform_threads(
        None,
        &mut k,
        &shape,
        &[1, 2, 3],
        Dir::Forward,
        Conv::Centred,
        threads,
    )?;
    Ok(k)
}

fn real_inverse<T: FftReal>(
    mut k: Vec<Complex<T>>,
    shape: [usize; 4],
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    transform_threads(
        None,
        &mut k,
        &shape,
        &[1, 2, 3],
        Dir::Inverse,
        Conv::Centred,
        threads,
    )?;
    let t = scoped_par::threads_for(std::mem::size_of_val(k.as_slice()), threads);
    scoped_par::for_each_run(out, 1, t, |first, run| {
        for (o, v) in run.iter_mut().zip(&k[first..]) {
            *o = super::super::kernels::math::canon::canon(v.re);
        }
    });
    Ok(())
}

/// `max |v|` over `ch`, NaN if any is: each thread folds its run, then the runs fold alike.
fn spectrum_peak<T: Real>(ch: &[Complex<T>], threads: usize) -> T {
    let max = |m: T, v: T| if v > m || T::is_nan(v) { v } else { m };
    let t = scoped_par::threads_for(std::mem::size_of_val(ch), threads);
    let run = |c: &[Complex<T>]| c.iter().map(|v| T::hypot(v.re, v.im)).fold(T::LOWEST, max);
    scoped_par::map_runs(ch, t, run)
        .into_iter()
        .fold(T::LOWEST, max)
}

/// The restored centre planes of `Ghosting._get_slices_to_restore` on an axis of length `n`.
pub(crate) fn restored(n: usize, restore: Option<f64>) -> std::ops::Range<usize> {
    let mid = n / 2;
    match restore {
        None => mid..mid + 1,
        Some(r) => {
            let half = ((r * n as f64).round_ties_even() as usize) / 2;
            mid.saturating_sub(half)..mid + half
        }
    }
}

/// `Ghosting.add_artifact` on every channel of `x` (shape `(C, X, Y, Z)`) into `out`.
#[allow(clippy::too_many_arguments)]
pub fn ghosting<T: FftReal + Real>(
    x: &[T],
    shape: [usize; 4],
    axis: usize,
    num_ghosts: usize,
    intensity: f64,
    restore: Option<f64>,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    if axis > 2 || num_ghosts == 0 {
        return Err(Error::Value(format!(
            "ghosting axis {axis} must be 0, 1 or 2 and num_ghosts {num_ghosts} positive"
        )));
    }
    let mut k = spectrum(x, shape, threads)?;
    let n = shape[axis + 1];
    let inner: usize = shape[axis + 2..].iter().product();
    let keep = restored(n, restore);
    let w = <T as Real>::from_f64(1.0 - intensity);
    // one `inner` run is one index along `axis`, so whole runs are scaled or skipped
    let t = scoped_par::threads_for(std::mem::size_of_val(k.as_slice()), threads);
    scoped_par::for_each_run(&mut k, inner.max(1), t, |first, run| {
        for (r, plane) in run.chunks_mut(inner.max(1)).enumerate() {
            let j = (first + r) % n.max(1);
            if j.is_multiple_of(num_ghosts) && !keep.contains(&j) {
                for v in plane {
                    *v = Complex::new(v.re * w, v.im * w);
                }
            }
        }
    });
    real_inverse(k, shape, out, threads)
}

/// torchio's ramp at `[i, j, k]`: `((1 * p0[i]) * p1[j]) * p2[k]` in complex64.
pub(crate) fn ramp(shape: [usize; 3], at: [usize; 3]) -> Complex<f32> {
    let mut r = Complex::new(1f32, 0.0);
    for a in 0..3 {
        let (n, h) = (shape[a] as f64, (shape[a] / 2) as f64);
        let theta = 2.0 * std::f64::consts::PI * (at[a] as f64 - h) * h / n;
        r *= Complex::new(theta.cos() as f32, theta.sin() as f32);
    }
    r
}

/// The k-space voxel of each spike position (in `[0, 1)`) on a `spatial` grid.
pub(crate) fn spike_voxels(positions: &[[f64; 3]], spatial: [usize; 3]) -> Vec<[usize; 3]> {
    positions
        .iter()
        .map(|p| {
            [0, 1, 2].map(|a| ((p[a] * spatial[a] as f64).floor() as usize).min(spatial[a] - 1))
        })
        .collect()
}

/// `Spike.add_artifact` on every channel of `x` with spikes at `positions` (in `[0, 1)`).
pub fn spike<T: FftReal + Real>(
    x: &[T],
    shape: [usize; 4],
    positions: &[[f64; 3]],
    intensity: f64,
    invert: bool,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    let spatial = [shape[1], shape[2], shape[3]];
    let n: usize = spatial.iter().product();
    let mut k = spectrum(x, shape, threads)?;
    let at = spike_voxels(positions, spatial);
    let f = <T as Real>::from_f64(intensity);
    for ch in k.chunks_mut(n.max(1)) {
        for idx in &at {
            let peak = spectrum_peak(ch, threads);
            let r = ramp(spatial, *idx);
            let a = peak * f;
            let (re, im) = (
                <T as Real>::from_f64(r.re.into()),
                <T as Real>::from_f64(r.im.into()),
            );
            let delta = Complex::new(a * re, a * im);
            let v = &mut ch[(idx[0] * spatial[1] + idx[1]) * spatial[2] + idx[2]];
            *v = if invert { *v - delta } else { *v + delta };
        }
    }
    real_inverse(k, shape, out, threads)
}
