//! Translation estimate of a repetition group (the estimator of `m4raw_registration.estimate_shift`
//! and `group_shifts`, used by M4Raw's `_group_shifts` when no shift store is declared).
//!
//! Per coil, the cross-power of two repetitions summed over the registration window is
//! inverse-transformed (centred, `kernels::fft`) in float32, its modulus summed over coils and
//! peaked on the integer grid; the peak is refined by a matrix DFT (`kernels::linalg::mix`) on a
//! grid `UPSAMPLE` times finer, in float64. Shifts are relative to the group's first repetition, in
//! load order. Pure: the caller reads the volumes and keeps the estimates.

use super::super::super::core::error::{Error, Result};
use super::super::fft::{Dir, fft2c};
use super::super::linalg::mix::mix_threads;
use super::super::linalg::{Planes, PlanesMut};
use super::super::math::Real;
use super::super::math::elementwise::magnitude_threads;
use super::super::math::permute::permute_threads;
use super::super::shift::centred_freqs;
use num_complex::Complex;

/// Central slices a group's shifts are estimated on (`REGISTRATION_SLICES`).
pub const SLICES: usize = 4;
/// Sub-pixel grid of the refinement (`SHIFT_UPSAMPLE`): shifts land on `1/UPSAMPLE` px.
pub const UPSAMPLE: usize = 50;

/// `registration_window`: the central slices of an `s`-slice volume.
pub fn window(s: usize) -> std::ops::Range<usize> {
    let lo = s.saturating_sub(SLICES) / 2;
    lo..(s.min(lo + SLICES))
}

/// Per coil, `sum_s ref * conj(mov)` in float64, `(C, H, W)` of `(S, C, H, W)` volumes.
fn cross_power<T: Real>(
    r: &[Complex<T>],
    m: &[Complex<T>],
    [s, c, h, w]: [usize; 4],
) -> Vec<Complex<f64>> {
    let plane = c * h * w;
    let mut out = vec![Complex::new(0.0, 0.0); plane];
    for sl in 0..s {
        let base = sl * plane;
        for (o, (a, b)) in out
            .iter_mut()
            .zip(r[base..base + plane].iter().zip(&m[base..base + plane]))
        {
            let (a, b) = (
                Complex::new(a.re.to_f64(), a.im.to_f64()),
                Complex::new(b.re.to_f64(), b.im.to_f64()),
            );
            *o += a * b.conj();
        }
    }
    out
}

/// `estimate_shift` on a `(C, H, W)` cross-power: `(dy, dx)` of the moving volume.
fn peak(
    p: &[Complex<f64>],
    (c, h, w): (usize, usize, usize),
    threads: usize,
) -> Result<(f64, f64)> {
    // The coarse surface is float32 as the owner's `product.to(complex64)` is.
    let mut buf: Vec<Complex<f32>> = p
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    fft2c(&mut buf, (h, w, 1), Dir::Inverse, threads)?;
    let mut modulus = vec![0f32; c * h * w];
    magnitude_threads(&buf, &mut modulus, threads)?;
    let mut surface = vec![0f32; h * w];
    for coil in modulus.chunks_exact(h * w) {
        for (acc, m) in surface.iter_mut().zip(coil) {
            *acc += *m;
        }
    }
    let (py, px) = first_max(&surface, w);
    let (coarse_y, coarse_x) = (py as f64 - (h / 2) as f64, px as f64 - (w / 2) as f64);
    let region = (3 * UPSAMPLE).div_ceil(2);
    let grid: Vec<f64> = (0..region)
        .map(|i| (i as f64 - (region / 2) as f64) / UPSAMPLE as f64)
        .collect();
    let (fy, fx) = (centred_freqs::<f64>(h), centred_freqs::<f64>(w));
    let ey = dft_rows(&grid, coarse_y, &fy);
    let ex = dft_rows(&grid, coarse_x, &fx);
    // `ey @ P` per coil, then `(ey @ P) @ ex^T` as `ex` mixing the transposed rows: `(C, s, r)`.
    let mut tmp = vec![Complex::new(0.0, 0.0); c * region * w];
    let x = Planes::Complex(p);
    mix_threads(
        &ey,
        false,
        x,
        (c, h, w),
        region,
        PlanesMut::Complex(&mut tmp),
        threads,
    )?;
    let mut tmp_t = vec![Complex::new(0.0, 0.0); tmp.len()];
    permute_threads(&tmp, &[c, region, w], &[0, 2, 1], &mut tmp_t, threads)?;
    let mut out = vec![Complex::new(0.0, 0.0); c * region * region];
    let x = Planes::Complex(&tmp_t[..]);
    let y = PlanesMut::Complex(&mut out);
    mix_threads(&ex, false, x, (c, w, region), region, y, threads)?;
    let mut fine = vec![0f64; region * region];
    for coil in out.chunks_exact(region * region) {
        for (s, row) in coil.chunks_exact(region).enumerate() {
            for (r, z) in row.iter().enumerate() {
                fine[r * region + s] += crate::kernels::math::exact::cabs(*z);
            }
        }
    }
    let (my, mx) = first_max(&fine, region);
    Ok((-(coarse_y + grid[my]), -(coarse_x + grid[mx])))
}

/// `exp(2 pi i (coarse + grid) f)` for every grid point and frequency, row-major `(region, n)`.
fn dft_rows(grid: &[f64], coarse: f64, f: &[f64]) -> Vec<Complex<f64>> {
    let mut out = Vec::with_capacity(grid.len() * f.len());
    for g in grid {
        for fk in f {
            let phi = 2.0 * std::f64::consts::PI * (coarse + g) * fk;
            out.push(Complex::new(phi.cos(), phi.sin()));
        }
    }
    out
}

/// First index of the maximum as `torch.argmax` returns it (a NaN wins), as `(row, col)` of width `w`.
fn first_max<T: Real>(v: &[T], w: usize) -> (usize, usize) {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if x.is_nan() {
            best = i;
            break;
        }
        if *x > v[best] {
            best = i;
        }
    }
    (best / w, best % w)
}

/// Each volume's `(dy, dx)` against the first (`(0, 0)` for the first): `volumes` are the window
/// slices of one group's repetitions, each `(S, C, H, W)` in `shape`.
pub fn group_shifts<T: Real>(
    volumes: &[Vec<Complex<T>>],
    shape: [usize; 4],
    threads: usize,
) -> Result<Vec<(f64, f64)>> {
    let [s, c, h, w] = shape;
    let want = s * c * h * w;
    if volumes.is_empty() || volumes.iter().any(|v| v.len() != want) || s == 0 || h == 0 || w == 0 {
        return Err(Error::Value(format!(
            "[M4Raw] registration needs repetitions of one (S, C, H, W) = {shape:?} volume"
        )));
    }
    let mut out = vec![(0.0, 0.0)];
    for v in &volumes[1..] {
        let p = cross_power(&volumes[0], v, shape);
        out.push(peak(&p, (c, h, w), threads)?);
    }
    Ok(out)
}
