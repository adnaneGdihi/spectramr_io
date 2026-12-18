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
use super::profile::{SIGMA_PER_THICKNESS, profile_taps};
use super::{Vol, VolRun};

pub(super) struct ThroughPlanePve;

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
    fn run(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
        let [b, c, d, h, w] = v.shape;
        if v.theta <= 0.0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        let plane = h * w;
        if v.geom.mode == Mode::Multislice2d {
            let taps = weights(v.geom.thickness_over_pitch(NAME)?, v.theta);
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
            return Ok(());
        }
        let win = kz_window(d, v.theta);
        out.copy_from_slice(x);
        let shape = [b * c, d, plane];
        transform_inplace(out, &shape, &[1], Dir::Forward, Conv::Centred)?;
        for bc in 0..b * c {
            for k in 0..d {
                out[(bc * d + k) * plane..(bc * d + k + 1) * plane]
                    .iter_mut()
                    .for_each(|z| *z *= win[k]);
            }
        }
        transform_inplace(out, &shape, &[1], Dir::Inverse, Conv::Centred)
    }
}
