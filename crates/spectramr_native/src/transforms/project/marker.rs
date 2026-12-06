//! `SyntheticMarkerTransform` (`data/transforms/synthetic_marker.py:27`): a copy of `input`
//! named `marker` whose data is `amplitude * peak * max_m exp(-d_m^2 / (2 sigma^2))` over the
//! `(H, W)` plane, broadcast over channels and depth, in the input's real dtype; `peak` is
//! `max |input|` clamped below at float32's `tiny` (`kernels::select::peak_abs`; a NaN input
//! gives a NaN peak, as the owner's `amax`).
//!
//! Arithmetic follows torch's promotion: float32 centres and distances, the plane in float32,
//! the product in the input's precision. `exp` is libm's (torch's float32 `exp` is SLEEF's,
//! within one ulp), so the marker is a 1-ulp parity. Draws: the owner's centre uniforms
//! (`given`), else a Philox stream keyed exactly as the owner's generator, by the fixed `seed`
//! or by `(run_seed, "synthetic_marker", file_id, slice_index)`, so a sample keeps its dots on
//! every pass. Peak memory: the plane and the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::select::peak_abs;
use super::super::super::rng::{Item, Stream, derive_seed};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

pub struct SyntheticMarker {
    pub num_markers: usize,
    pub sigma_px: f64,
    pub amplitude: f64,
    pub seed: Option<i64>,
    pub run_seed: Option<i64>,
    /// The owner's `torch.rand(n, 2)` (parity).
    pub given: Option<Vec<f32>>,
}

impl SyntheticMarker {
    fn uniforms(&self, s: &Subject<'_>, ctx: &StageCtx) -> Result<Vec<f32>> {
        if let Some(g) = &self.given {
            return Ok(g.clone());
        }
        let stream = match self.seed {
            Some(v) => Stream::from_seed(derive_seed(
                Item::Int(i128::from(v)),
                "synthetic_marker",
                &[],
            )?),
            None => {
                // The owner's file_id refusal comes first, then the scope check.
                let st = StageCtx::per_sample_stream(s, "synthetic_marker", self.run_seed, None)?;
                ctx.open("synthetic_marker")?;
                st
            }
        };
        let mut u = vec![0f32; 2 * self.num_markers];
        stream.fill_uniform_f32(0, &mut u)?;
        Ok(u)
    }

    fn plane(&self, u: &[f32], h: usize, w: usize) -> Vec<f32> {
        let den = (2.0 * self.sigma_px.powi(2)) as f32;
        let mut plane = vec![f32::NEG_INFINITY; h * w];
        for c in u.as_chunks::<2>().0 {
            let (cy, cx) = (c[0] * h as f32, c[1] * w as f32);
            for (q, p) in plane.iter_mut().enumerate() {
                let (dy, dx) = ((q / w) as f32 - cy, (q % w) as f32 - cx);
                let v = (-(dy * dy + dx * dx) / den).exp();
                if v > *p || v.is_nan() {
                    *p = v;
                }
            }
        }
        plane
    }
}

impl Stage for SyntheticMarker {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains("input") {
            return Err(Error::Key(
                "synthetic_marker needs subject['input'] to size the marker".into(),
            ));
        }
        let u = self.uniforms(s, ctx)?;
        let img = s.image("input")?;
        let x = img.data();
        let sh = x.shape().to_vec();
        let (c, h, w, d) = (sh[0], sh[1], sh[2], sh[3]);
        let plane = self.plane(&u, h, w);
        let tiny = f32::MIN_POSITIVE;
        let at = |q: usize| plane[(q / d) % (h * w)];
        let n = c * h * w * d;
        let out = match x.dtype() {
            DType::F32 | DType::C64 => {
                let peak = match x.dtype() {
                    DType::F32 => peak_abs(x.view::<f32>()?, |v| v, tiny),
                    _ => peak_abs(x.view::<Complex<f32>>()?, |z| z.norm(), tiny),
                };
                let k = self.amplitude as f32 * peak;
                Array::owned(&sh, (0..n).map(|q| k * at(q)).collect::<Vec<f32>>())?
            }
            DType::F64 | DType::C128 => {
                let peak = match x.dtype() {
                    DType::F64 => peak_abs(x.view::<f64>()?, |v| v, f64::from(tiny)),
                    _ => peak_abs(x.view::<Complex<f64>>()?, |z| z.norm(), f64::from(tiny)),
                };
                let k = self.amplitude * peak;
                Array::owned(
                    &sh,
                    (0..n).map(|q| k * f64::from(at(q))).collect::<Vec<f64>>(),
                )?
            }
            dt => {
                return Err(Error::Type(format!(
                    "synthetic_marker on the plane sizes its dots from a float or complex input, \
                     not torch.{}",
                    dt.name()
                )));
            }
        };
        let mut marker = img.clone();
        marker.set_data(out)?;
        s.insert("marker".into(), Entry::Image(marker));
        Ok(())
    }
}
