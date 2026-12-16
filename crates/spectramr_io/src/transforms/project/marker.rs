//! `SyntheticMarkerTransform` (`data/transforms/synthetic_marker.py:27`): a copy of `input`
//! named `marker` whose data is `amplitude * peak * max_m exp(-d_m^2 / (2 sigma^2))` over the
//! `(H, W)` plane, broadcast over channels and depth, in the input's real dtype; `peak` is
//! `max |input|` clamped below at float32's `tiny` (`kernels::select::peak_abs`; a NaN input
//! gives a NaN peak, as the owner's `amax`).
//!
//! Arithmetic follows torch's promotion: float32 centres and distances, the plane in float32,
//! the product in the input's precision. `exp` is libm's (torch's float32 `exp` is SLEEF's,
//! within one ulp), so the marker is a 1-ulp parity. Draws: a Philox stream keyed exactly as the
//! owner's generator, by the fixed `seed` or by `(run_seed, "synthetic_marker", file_id,
//! slice_index)`, so a sample keeps its dots on every pass; or the owner's `torch.rand(n, 2)`
//! replayed as `SyntheticMarkerTransform.centres` (neither path touches the draw counter).
//! Built from the shell's `_plane_options`. Peak memory: the plane and the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::select::peak_abs;
use super::super::super::rng::{DrawId, Item};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, StageSpec};
use num_complex::Complex;

const OP: &str = "SyntheticMarkerTransform";

/// An optional int option (`None` or an int).
pub(super) fn maybe_int(
    a: &Args<'_>,
    k: &'static str,
) -> std::result::Result<Option<i64>, Refusal> {
    match a.value(k)? {
        Meta::None => Ok(None),
        _ => a.int(k).map(Some),
    }
}

impl StageSpec for SyntheticMarker {
    const SPEC: Spec = Spec {
        name: OP,
        options: &[
            Opt::required("num_markers", Ty::Int),
            Opt::required("sigma_px", Ty::Number),
            Opt::required("amplitude", Ty::Number),
            Opt::required("seed", Ty::Maybe(&Ty::Int)),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(SyntheticMarker {
            num_markers: usize::try_from(a.int("num_markers")?)
                .map_err(|_| a.wrong_value("num_markers"))?,
            sigma_px: a.number("sigma_px")?,
            amplitude: a.number("amplitude")?,
            seed: maybe_int(a, "seed")?,
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
}

pub struct SyntheticMarker {
    pub num_markers: usize,
    pub sigma_px: f64,
    pub amplitude: f64,
    pub seed: Option<i64>,
    pub run_seed: Option<i64>,
}

impl SyntheticMarker {
    fn uniforms(&self, s: &Subject<'_>, ctx: &mut StageCtx) -> Result<Vec<f32>> {
        if let Some(g) = ctx.replayed_as::<Vec<f32>>(OP, "centres", 0)? {
            if g.len() != 2 * self.num_markers {
                return Err(Error::Value(format!(
                    "{} replayed centre uniforms for {} markers",
                    g.len(),
                    self.num_markers
                )));
            }
            return Ok(g);
        }
        let stream = match self.seed {
            Some(v) => DrawId::Marker.stream(Item::Int(i128::from(v)))?,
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
                    _ => peak_abs(
                        x.view::<Complex<f32>>()?,
                        crate::kernels::math::exact::cabs,
                        tiny,
                    ),
                };
                let k = self.amplitude as f32 * peak;
                Array::owned(&sh, (0..n).map(|q| k * at(q)).collect::<Vec<f32>>())?
            }
            DType::F64 | DType::C128 => {
                let peak = match x.dtype() {
                    DType::F64 => peak_abs(x.view::<f64>()?, |v| v, f64::from(tiny)),
                    _ => peak_abs(
                        x.view::<Complex<f64>>()?,
                        crate::kernels::math::exact::cabs,
                        f64::from(tiny),
                    ),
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
        let mut out = out;
        out.canonical_nan();
        marker.set_data(out)?;
        s.insert("marker".into(), Entry::Image(marker));
        Ok(())
    }
}
