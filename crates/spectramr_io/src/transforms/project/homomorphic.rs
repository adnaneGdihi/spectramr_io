//! `HomomorphicBiasFieldDecomposition` and `HomomorphicBiasFieldCorrection`
//! (`data/transforms/homomorphic_bias_field.py:49`, `:223`). Both low-pass with the owner's
//! `_gaussian_smooth`: a `k x k` Gaussian (`exp(-(j - k/2)^2 / 2σ^2)`, the outer product normalised
//! by its sum, which is the product of the 1-D taps normalised by theirs) over axes 1 and 2 of
//! `(C, W, H, D)`, zero padded by `k / 2` (`F.conv2d(.., padding=k // 2, groups=C)` per depth
//! slice). Here it is two `kernels::conv::correlate1d_threads` passes in float64 with one rounding
//! to the image's precision.
//!
//! Decomposition: `log_image = log(|x| + ε)`, `log_bias = G * log_image`,
//! `log_anatomy = log_image - log_bias`, both added as `ScalarImage`s with the image's affine.
//! Correction: `m = |y| > f max_c |y|` per channel, `b = G*(m log max(|y|, 1e-12)) /
//! max(G*m, 1e-6)`, centred to zero mean over `m` per channel and zeroed off `m`;
//! `y <- y exp(-b)`, and `b` stored under `store_bias_key`.
//!
//! Equivalence: allclose. torch's float32 `conv2d` sums the `k^2` products in an order of its
//! choosing (oneDNN), its `log`/`exp` are SIMD (within an ulp of libm's), and the correction's
//! per-channel sums cascade in float32; the bounds and the measured errors are in the parity
//! tests. Keys, messages and refusals as the owner's. float32 and float64 (the correction's
//! `working` precision; the decomposition also takes complex, as `|x|`); integer and held
//! precisions raise by name. No draws. Peak memory: decomposition five float64 copies of the
//! image (magnitude, log, two smoothing passes, bias) plus its two outputs; correction nine
//! (magnitude, mask, masked log, two passes for each of two smoothings, bias, the image in
//! float64) plus its two outputs. SIMD: the smoothing passes are `kernels::conv`'s multiversioned
//! correlate (AVX2/AVX-512) and the complex magnitude `magnitude_threads`; the per-element
//! `ln`/`exp`, masks and the float32 roundings are scalar loops (no SIMD variant).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::conv::{ExtendMode, correlate1d_threads};
use super::super::super::kernels::select::peak_abs;
use super::super::super::sample::array::Array;
use super::super::super::sample::cast;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx, put_computed};

/// `_gaussian_smooth` of `v` `(C, W, H, D)` in float64.
pub fn smooth(v: &[f64], shape: &[usize], sigma: f64, k: usize, t: usize) -> Result<Vec<f64>> {
    let g = taps(sigma, k);
    let mut a = vec![0f64; v.len()];
    correlate1d_threads(Some(v), &mut a, shape, 1, &g, ExtendMode::Constant(0.0), t)?;
    let mut b = vec![0f64; v.len()];
    correlate1d_threads(Some(&a), &mut b, shape, 2, &g, ExtendMode::Constant(0.0), t)?;
    Ok(b)
}

/// The normalised 1-D taps of `_gaussian_smooth`.
pub fn taps(sigma: f64, k: usize) -> Vec<f64> {
    let c = (k / 2) as f64;
    let g: Vec<f64> = (0..k)
        .map(|j| (-((j as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = g.iter().sum();
    g.iter().map(|x| x / s).collect()
}

/// `|x|` in float64 and the real dtype it is computed in (torch's `abs` is `hypot` for complex).
fn abs_f64(x: &Array<'_>, complex_ok: bool, op: &str, t: usize) -> Result<(Vec<f64>, DType)> {
    Ok(match x.dtype() {
        DType::F32 => (
            x.view::<f32>()?
                .iter()
                .map(|v| f64::from(v.abs()))
                .collect(),
            DType::F32,
        ),
        DType::F64 => (
            x.view::<f64>()?.iter().map(|v| v.abs()).collect(),
            DType::F64,
        ),
        DType::C64 if complex_ok => {
            let m = cast::magnitude(x, t)?;
            (
                m.view::<f32>()?.iter().map(|&v| f64::from(v)).collect(),
                DType::F32,
            )
        }
        DType::C128 if complex_ok => (cast::magnitude(x, t)?.view::<f64>()?.to_vec(), DType::F64),
        d => {
            return Err(Error::Type(format!(
                "{op} on the plane reads float32 or float64{} images, not torch.{}",
                if complex_ok { " (or complex)" } else { "" },
                d.name()
            )));
        }
    })
}

/// `v` rounded to `dt` (float32 or float64), every operation before it in float64.
fn round(v: impl Iterator<Item = f64>, dt: DType, shape: &[usize]) -> Result<Array<'static>> {
    match dt {
        DType::F32 => Array::owned(shape, v.map(|x| x as f32).collect::<Vec<_>>()),
        _ => Array::owned(shape, v.collect::<Vec<_>>()),
    }
}

/// `x` in the precision `dt` computes in: float32 rounding for float32, unchanged for float64.
fn r(dt: DType, x: f64) -> f64 {
    if dt == DType::F32 {
        f64::from(x as f32)
    } else {
        x
    }
}

fn add_image(
    s: &mut Subject<'_>,
    name: &str,
    mut data: Array<'static>,
    affine: [[f64; 4]; 4],
) -> Result<()> {
    data.canonical_nan();
    let img = Image::held(data, affine, Kind::Scalar, Domain::Image)?;
    s.insert(name.to_owned(), Entry::Image(img));
    Ok(())
}

pub struct Decomposition {
    pub epsilon: f64,
    pub smoothness: f64,
    pub kernel_size: usize,
    pub image_key: String,
    pub bias_key: String,
    pub anatomy_key: String,
    pub enabled: bool,
}

impl Stage for Decomposition {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if !s.contains(&self.image_key) {
            return Err(Error::Key(format!(
                "HomomorphicBiasField: image key {} is not in the subject.",
                pyrepr::string(&self.image_key)
            )));
        }
        let img = s.image(&self.image_key)?;
        let affine = *img.affine();
        let sh = img.data().shape().to_vec();
        let (m, dt) = abs_f64(
            img.data(),
            true,
            "HomomorphicBiasFieldDecomposition",
            ctx.threads,
        )?;
        let eps = r(dt, self.epsilon);
        let log: Vec<f64> = m.iter().map(|&v| r(dt, r(dt, v + eps).ln())).collect();
        let bias = smooth(&log, &sh, self.smoothness, self.kernel_size, ctx.threads)?;
        let bias: Vec<f64> = bias.into_iter().map(|v| r(dt, v)).collect();
        let anatomy = log.iter().zip(&bias).map(|(a, b)| a - b);
        let anatomy = round(anatomy, dt, &sh)?;
        add_image(s, &self.bias_key, round(bias.into_iter(), dt, &sh)?, affine)?;
        add_image(s, &self.anatomy_key, anatomy, affine)
    }
}

pub struct Correction {
    pub smoothness: f64,
    pub kernel_size: usize,
    pub foreground_fraction: f64,
    pub image_key: String,
    pub store_bias_key: String,
}

impl Stage for Correction {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let op = "homomorphic_bias_correction";
        if !s.contains(&self.image_key) {
            let keys: Vec<String> = s.sorted_keys().into_iter().map(pyrepr::string).collect();
            return Err(Error::Key(format!(
                "{op}: subject has no {} image (keys: [{}])",
                pyrepr::string(&self.image_key),
                keys.join(", ")
            )));
        }
        let img = s.image(&self.image_key)?;
        let (affine, x, sh) = (*img.affine(), img.data(), img.data().shape().to_vec());
        if x.dtype().is_complex() {
            return Err(Error::Value(format!(
                "{op} needs a real magnitude image (C, H, W) or (C, W, H, D); got dtype=torch.{}, \
                 shape={}",
                x.dtype().name(),
                pyrepr::shape(&sh)
            )));
        }
        let (m, dt) = abs_f64(x, false, "HomomorphicBiasFieldCorrection", ctx.threads)?;
        let per = m.len().checked_div(sh[0]).unwrap_or(0);
        let mut fg = vec![0f64; m.len()];
        let mut num = vec![0f64; m.len()];
        for (c, chunk) in m.chunks(per.max(1)).enumerate().take(sh[0]) {
            let peak = peak_abs(chunk, |v| v, f64::NEG_INFINITY);
            let thr = r(dt, self.foreground_fraction * peak);
            for (i, &v) in chunk.iter().enumerate() {
                let k = c * per + i;
                fg[k] = if v > thr { 1.0 } else { 0.0 };
                num[k] = r(dt, fg[k] * r(dt, v.max(1e-12).ln()));
            }
        }
        let a = smooth(&num, &sh, self.smoothness, self.kernel_size, ctx.threads)?;
        let d = smooth(&fg, &sh, self.smoothness, self.kernel_size, ctx.threads)?;
        let mut b: Vec<f64> = a
            .iter()
            .zip(&d)
            .map(|(&a, &d)| r(dt, r(dt, a) / r(dt, d).max(1e-6)))
            .collect();
        for c in 0..sh[0] {
            let (bc, fc) = (&mut b[c * per..][..per], &fg[c * per..][..per]);
            let total: f64 = bc.iter().zip(fc).map(|(v, f)| v * f).sum();
            let count: f64 = fc.iter().sum();
            let centre = r(dt, r(dt, total) / count.max(1.0));
            for (v, f) in bc.iter_mut().zip(fc) {
                *v = r(dt, r(dt, *v - centre) * f);
            }
        }
        let y: Vec<f64> = match dt {
            DType::F32 => x.view::<f32>()?.iter().map(|&v| f64::from(v)).collect(),
            _ => x.view::<f64>()?.to_vec(),
        };
        let out = y.iter().zip(&b).map(|(v, b)| v * r(dt, (-b).exp()));
        put_computed(s, &self.image_key, round(out, dt, &sh)?)?;
        add_image(
            s,
            &self.store_bias_key,
            round(b.into_iter(), dt, &sh)?,
            affine,
        )
    }
}
