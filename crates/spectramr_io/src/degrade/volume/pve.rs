//! `through_plane_pve` (`catalogue/multislice_pve.py`, D61): partial-volume averaging across the
//! slice profile. Multislice convolves the stack along D with the profile taps (replicate padded,
//! the owner's `convolve_along_slices`); 3-D tapers kz with `1 - theta (1 - hamming(f))`.
//! theta = 0 is the identity in both. Equivalence: the taps in float64 as the owner's, the
//! convolution accumulated in float64 and rounded once (torch accumulates in float32), the kz
//! window in float32 as the owner's, one FFT rounding for 3-D.

use super::super::super::core::error::Result;
use super::super::super::kernels::fft::{Conv, Dir, transform_inplace};
use super::super::C32;
use super::geometry::Mode;
use super::plan::VolPlan;
use super::profile::{SIGMA_PER_THICKNESS, profile_taps};
use super::{Vol, VolRun};

pub(crate) struct ThroughPlanePve;

pub(super) const NAME: &str = "through_plane_pve";

/// Weights of the slices (pitch 1) for `sigma = theta thickness / 2`, float32 as the owner's.
fn weights(thickness: f64, theta: f64) -> Vec<f32> {
    profile_taps(thickness, theta * SIGMA_PER_THICKNESS * thickness)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// `kz_window`: `1 - theta (1 - (0.54 + 0.46 cos(2 pi f)))`, `f = (k - n // 2) / n`, DC at `n // 2`.
fn kz_window(n: usize, theta: f64) -> Vec<f32> {
    (0..n)
        .map(|k| {
            let f = (k as f32 - (n / 2) as f32) / n as f32;
            let ham = 0.54f32 + 0.46f32 * (2.0 * std::f32::consts::PI * f).cos();
            1.0 - theta as f32 * (1.0 - ham)
        })
        .collect()
}

impl VolRun for ThroughPlanePve {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        Ok(Some(if v.geom.mode == Mode::Multislice2d {
            VolPlan::Taps(weights(v.geom.thickness_over_pitch(NAME)?, v.theta))
        } else {
            VolPlan::KzWindow(kz_window(v.shape[2], v.theta))
        }))
    }
}

/// The multislice convolution along D, replicate padded, accumulated in float64.
pub(super) fn run_taps(taps: &[f32], v: &Vol, x: &[C32], out: &mut [C32]) {
    let [b, c, d, h, w] = v.shape;
    let plane = h * w;
    let left = (taps.len() - 1) / 2;
    for bc in 0..b * c {
        let base = bc * d * plane;
        for k in 0..d {
            let dst = &mut out[base + k * plane..base + (k + 1) * plane];
            for (i, o) in dst.iter_mut().enumerate() {
                let (mut re, mut im) = (0f64, 0f64);
                for (t, &wt) in taps.iter().enumerate() {
                    let src = (k + t).saturating_sub(left).min(d - 1);
                    let z = x[base + src * plane + i];
                    re += f64::from(wt) * f64::from(z.re);
                    im += f64::from(wt) * f64::from(z.im);
                }
                *o = C32::new(re as f32, im as f32);
            }
        }
    }
}

/// The 3-D kz taper: centred FFT along D, the window, the inverse.
pub(super) fn run_window(win: &[f32], v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let plane = h * w;
    out.copy_from_slice(x);
    let shape = [b * c, d, plane];
    transform_inplace(out, &shape, &[1], Dir::Forward, Conv::Centred)?;
    for bc in 0..b * c {
        for (k, &wk) in win.iter().enumerate().take(d) {
            out[(bc * d + k) * plane..(bc * d + k + 1) * plane]
                .iter_mut()
                .for_each(|z| *z *= wk);
        }
    }
    transform_inplace(out, &shape, &[1], Dir::Inverse, Conv::Centred)
}

/// The kz window as the `D x D` map it applies along D, `M = F_c^H diag(win) F_c` (row-major,
/// float64, rounded once): what the device multiplies by. With `a(j) = (j - n // 2) mod n` the
/// map is circulant in `a`: `M[k][j] = c[(a(k) - a(j)) mod n]`, `c[t] = sum_q win[q]
/// e^{2 pi i a(q) t / n} / n`, so it costs `n^2` phases.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn window_matrix(win: &[f32]) -> Vec<C32> {
    let n = win.len();
    let a = |j: usize| (j + n - n / 2) % n;
    let col: Vec<C32> = (0..n)
        .map(|t| {
            let (mut re, mut im) = (0f64, 0f64);
            for (q, &wq) in win.iter().enumerate() {
                let ph = std::f64::consts::TAU * ((a(q) * t) % n) as f64 / n as f64;
                re += f64::from(wq) * ph.cos();
                im += f64::from(wq) * ph.sin();
            }
            C32::new((re / n as f64) as f32, (im / n as f64) as f32)
        })
        .collect();
    let mut m = vec![C32::new(0.0, 0.0); n * n];
    for k in 0..n {
        for j in 0..n {
            m[k * n + j] = col[(a(k) + n - a(j)) % n];
        }
    }
    m
}

#[cfg(test)]
mod window_tests {
    use super::*;

    /// The device's `D x D` map equals the host's centred FFT, window and inverse along D.
    #[test]
    fn window_matrix_is_the_fft_taper() {
        for d in [1usize, 2, 5, 8, 9] {
            let win = kz_window(d, 0.7);
            let x: Vec<C32> = (0..d)
                .map(|k| C32::new((k as f32 * 0.37).sin() + 1.0, (k as f32 * 1.3).cos()))
                .collect();
            let mut want = x.clone();
            transform_inplace(&mut want, &[1, d, 1], &[1], Dir::Forward, Conv::Centred).unwrap();
            want.iter_mut().zip(&win).for_each(|(z, &w)| *z *= w);
            transform_inplace(&mut want, &[1, d, 1], &[1], Dir::Inverse, Conv::Centred).unwrap();
            let m = window_matrix(&win);
            for k in 0..d {
                let got: C32 = (0..d).map(|j| m[k * d + j] * x[j]).sum();
                assert!(
                    (got - want[k]).norm() <= 1e-5 * (1.0 + want[k].norm()),
                    "d={d} k={k}"
                );
            }
        }
    }
}
