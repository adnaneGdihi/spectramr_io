//! `SyntheticMarkerTransform` (`data/transforms/synthetic_marker.py:27`): a copy of `input`
//! named `marker` whose data is `amplitude * peak * max_m exp(-d_m^2 / (2 sigma^2))` over the
//! `(H, W)` plane, broadcast over channels and depth, in the input's real dtype; `peak` is
//! `max |input|` clamped below at float32's `tiny`.
//!
//! Arithmetic follows torch's promotion: float32 centres and distances, the plane in float32,
//! the product in the input's precision. `exp` is libm's (torch's float32 `exp` is SLEEF's,
//! within one ulp), so the marker is a 1-ulp parity. Draws: the owner's centre uniforms
//! (`given`), else a Philox stream keyed exactly as the owner's generator, by the fixed `seed`
//! or by `(run_seed, "synthetic_marker", file_id, slice_index)`, so a sample keeps its dots on
//! every pass. Peak memory: the plane and the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::rng::{Item, Stream, derive_seed};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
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

fn text(e: Option<&Entry<'_>>) -> Result<Option<String>> {
    Ok(match e {
        None | Some(Entry::Meta(Meta::None)) => None,
        Some(Entry::Meta(Meta::Str(s))) => Some(s.clone()),
        Some(Entry::Meta(Meta::Int(v))) => Some(v.to_string()),
        Some(Entry::Array { data, .. }) if data.dtype() == DType::I64 && !data.is_empty() => {
            Some(data.view::<i64>()?[0].to_string())
        }
        Some(_) => {
            return Err(Error::Type(
                "synthetic_marker keys must be str or int".into(),
            ));
        }
    })
}

impl SyntheticMarker {
    fn uniforms(&self, s: &Subject<'_>) -> Result<Vec<f32>> {
        if let Some(g) = &self.given {
            return Ok(g.clone());
        }
        let seed =
            match self.seed {
                Some(v) => derive_seed(Item::Int(i128::from(v)), "synthetic_marker", &[])?,
                None => {
                    let fid = text(s.get("file_id"))?.filter(|f| !f.is_empty()).ok_or_else(|| {
                    let mut keys: Vec<String> = s.keys().map(str::to_string).collect();
                    keys.sort();
                    Error::Value(format!(
                        "synthetic_marker draws its randomness per sample from `file_id` so \
                         that validation is repeatable, and this subject carries none (keys: \
                         {}). The dataset must set subject['file_id'].",
                        super::super::super::sample::pyrepr::list(&keys)
                    ))
                })?;
                    let slice = text(s.get("slice_index"))?.unwrap_or_else(|| "None".into());
                    let token = format!("synthetic_marker|{fid}|{slice}|None");
                    let root = i128::from(self.run_seed.unwrap_or(0));
                    derive_seed(Item::Int(root), "data_sample", &[Item::Str(&token)])?
                }
            };
        let mut u = vec![0f32; 2 * self.num_markers];
        Stream::from_seed(seed).fill_uniform_f32(0, &mut u)?;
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
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if !s.contains("input") {
            return Err(Error::Key(
                "synthetic_marker needs subject['input'] to size the marker".into(),
            ));
        }
        let u = self.uniforms(s)?;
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
                    DType::F32 => x
                        .view::<f32>()?
                        .iter()
                        .fold(f32::NEG_INFINITY, |m, v| m.max(v.abs())),
                    _ => x
                        .view::<Complex<f32>>()?
                        .iter()
                        .fold(f32::NEG_INFINITY, |m, z| m.max(z.norm())),
                };
                let k = self.amplitude as f32 * peak.max(tiny);
                Array::owned(&sh, (0..n).map(|q| k * at(q)).collect::<Vec<f32>>())?
            }
            DType::F64 | DType::C128 => {
                let peak = match x.dtype() {
                    DType::F64 => x
                        .view::<f64>()?
                        .iter()
                        .fold(f64::NEG_INFINITY, |m, v| m.max(v.abs())),
                    _ => x
                        .view::<Complex<f64>>()?
                        .iter()
                        .fold(f64::NEG_INFINITY, |m, z| m.max(z.norm())),
                };
                let k = self.amplitude * peak.max(f64::from(tiny));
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
