//! `slice_crosstalk` (`catalogue/multislice_crosstalk.py`, D60): a neighbouring slice's RF pulse
//! partly saturates the spins of this slice. Slice `k` is scaled by
//! `prod over the adjacent slices (1 - s exp(-dt / T1))`, `s` the slab mean of the neighbour's
//! profile in closed form, `dt` from the slice order and TR ([`hop_intervals`]). Multislice only.
//! Equivalence: the gain in float64 rounded to float32 as the owner's; bitwise given the gain.

use super::super::super::core::error::Result;
use super::super::C32;
use super::profile::{SIGMA_PER_THICKNESS, hop_intervals};
use super::{Vol, VolRun};

pub(super) struct SliceCrosstalk {
    pub tr_ms: f64,
    pub t1_ms: f64,
    pub max_sigma_per_thickness: f64,
}

pub(super) const NAME: &str = "slice_crosstalk";
pub(super) const DEFAULT_TR_MS: f64 = 500.0;
pub(super) const DEFAULT_T1_MS: f64 = 1000.0;
pub(super) const DEFAULT_SIGMA: f64 = SIGMA_PER_THICKNESS;

/// The second antiderivative of erf: `x erf(x) + exp(-x^2) / sqrt(pi)`.
fn f(x: f64) -> f64 {
    x * libm::erf(x) + (-x * x).exp() / std::f64::consts::PI.sqrt()
}

/// Mean over a slab of `thickness` of the next slice's profile (centre distance 1, pitches).
pub(super) fn neighbour_saturation(thickness: f64, sigma: f64) -> f64 {
    let a = std::f64::consts::SQRT_2 * sigma;
    a / (2.0 * thickness) * (f((1.0 + thickness) / a) - 2.0 * f(1.0 / a) + f((1.0 - thickness) / a))
}

impl VolRun for SliceCrosstalk {
    fn run(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
        let [b, c, d, h, w] = v.shape;
        if v.theta <= 0.0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        let thk = v.geom.thickness_over_pitch(NAME)?;
        let s = neighbour_saturation(thk, v.theta * self.max_sigma_per_thickness * thk);
        let dt = hop_intervals(v.geom, (d, h), self.tr_ms / 1000.0, &[-1, 1])?;
        let gain: Vec<f32> = (0..d)
            .map(|k| {
                (0..2)
                    .map(|o| 1.0 - s * (-dt[o * d + k] / (self.t1_ms / 1000.0)).exp())
                    .product::<f64>() as f32
            })
            .collect();
        let plane = h * w;
        for bc in 0..b * c {
            for (k, &g) in gain.iter().enumerate() {
                let r = (bc * d + k) * plane..(bc * d + k + 1) * plane;
                for (o, z) in out[r.clone()].iter_mut().zip(&x[r]) {
                    *o = *z * g;
                }
            }
        }
        Ok(())
    }
}
