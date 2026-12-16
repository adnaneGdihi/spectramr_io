//! `ForegroundMaskExtractor`'s in-memory threshold (`foreground_mask_extractor.py:144`): the
//! first channel's `|x|` in float32, its 0.99 quantile over the values `> 0`
//! (`kernels::select::quantile_torch`, torch's rank and lerp) clamped below at `1e-6`, and
//! `|x| > float32(threshold) * upper` as a label map `(1, X, Y, Z)` in the source dtype (all
//! zeros when no value is positive). The sidecar lookup reads files and stays in the shell.
//!
//! Real inputs are bitwise; a complex input's `|z|` is `magnitude_threads` (one float32 ulp of
//! torch's, which can move a voxel sitting on the threshold). Peak memory: the magnitude, the
//! positive values and the mask.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::kernels::select::quantile_torch;
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

pub struct ForegroundMask {
    pub source: String,
    pub mask_name: String,
    pub threshold: f64,
}

/// `data[0].abs().float()`.
fn intensity(x: &Array<'_>, t: usize) -> Result<Vec<f32>> {
    let n = x.len() / x.shape()[0].max(1);
    Ok(match x.dtype() {
        DType::F32 => x.view::<f32>()?[..n].iter().map(|v| v.abs()).collect(),
        DType::F64 => x.view::<f64>()?[..n]
            .iter()
            .map(|v| v.abs() as f32)
            .collect(),
        DType::F16 => x.view::<F16>()?[..n]
            .iter()
            .map(|v| v.to_f32().abs())
            .collect(),
        DType::U8 => x.view::<u8>()?[..n].iter().map(|&v| f32::from(v)).collect(),
        DType::U16 => x.view::<u16>()?[..n]
            .iter()
            .map(|&v| f32::from(v))
            .collect(),
        DType::I16 => x.view::<i16>()?[..n]
            .iter()
            .map(|v| f32::from(v.wrapping_abs()))
            .collect(),
        DType::I32 => x.view::<i32>()?[..n]
            .iter()
            .map(|v| v.wrapping_abs() as f32)
            .collect(),
        DType::C64 => {
            let mut m = vec![0f32; n];
            magnitude_threads(&x.view::<Complex<f32>>()?[..n], &mut m, t)?;
            m
        }
        DType::C128 => {
            let mut m = vec![0f64; n];
            magnitude_threads(&x.view::<Complex<f64>>()?[..n], &mut m, t)?;
            m.into_iter().map(|v| v as f32).collect()
        }
        d => {
            return Err(Error::Type(format!(
                "ForegroundMaskExtractor of torch.{}",
                d.name()
            )));
        }
    })
}

/// `keep` as 1 / 0 in dtype `dt`.
fn as_dtype(keep: &[bool], dt: DType, shape: &[usize]) -> Result<Array<'static>> {
    let one = |b: bool| f32::from(u8::from(b));
    match dt {
        DType::F32 => Array::owned(shape, keep.iter().map(|&b| one(b)).collect()),
        DType::F64 => Array::owned(shape, keep.iter().map(|&b| f64::from(one(b))).collect()),
        DType::F16 => Array::owned(shape, keep.iter().map(|&b| F16::from_f32(one(b))).collect()),
        DType::U8 => Array::owned(shape, keep.iter().map(|&b| u8::from(b)).collect()),
        DType::U16 => Array::owned(shape, keep.iter().map(|&b| u16::from(b)).collect()),
        DType::I16 => Array::owned(shape, keep.iter().map(|&b| i16::from(b)).collect()),
        DType::I32 => Array::owned(shape, keep.iter().map(|&b| i32::from(b)).collect()),
        DType::C64 => Array::owned(
            shape,
            keep.iter().map(|&b| Complex::new(one(b), 0.0)).collect(),
        ),
        DType::C128 => Array::owned(
            shape,
            keep.iter()
                .map(|&b| Complex::new(f64::from(one(b)), 0.0))
                .collect(),
        ),
        d => Err(Error::Type(format!("a mask of {}", d.torch_name()))),
    }
}

impl Stage for ForegroundMask {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.source) {
            return Err(Error::Key(format!(
                "ForegroundMaskExtractor: source image '{}' is missing from the subject; there \
                 is nothing to derive a mask from.",
                self.source
            )));
        }
        if s.contains(&self.mask_name) {
            return Ok(());
        }
        let img = s.image(&self.source)?;
        let x = img.data();
        let m = intensity(x, ctx.threads)?;
        let positive: Vec<f32> = m.iter().copied().filter(|&v| v > 0.0).collect();
        let keep: Vec<bool> = if positive.is_empty() {
            vec![false; m.len()]
        } else {
            let mut scratch = vec![0f32; positive.len()];
            let q = quantile_torch(&positive, 0.99, usize::MAX, &mut scratch)?;
            let upper = if q < 1e-6 { 1e-6f32 } else { q };
            let cut = self.threshold as f32 * upper;
            m.iter().map(|&v| v > cut).collect()
        };
        let sh = x.shape();
        let mask = as_dtype(&keep, x.dtype(), &[1, sh[1], sh[2], sh[3]])?;
        let label = Image::new(mask, Some(*img.affine()), Kind::Label, Domain::Image)?;
        s.insert(self.mask_name.clone(), Entry::Image(label));
        Ok(())
    }
}
