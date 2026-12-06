//! The cine augmentations of `data/transforms/temporal_aug.py` on the frame (channel) axis, as
//! byte moves in any dtype: `PhaseShiftTransform` (`torch.roll`), `TemporalFlipTransform`
//! (`torch.flip`), `FrameDropoutTransform` (dropped frames set to zero). Each keyed image that is
//! a scalar image is replaced by a new scalar image with its affine (no metadata), in place, and
//! the stage's stamp is written. Draws: the owner's (`given`, parity), else the stage's streams
//! (`PhaseShiftTransform`, `TemporalFlipTransform`, `FrameDropoutTransform`).
//! Peak memory: one output image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};

/// The keyed scalar images, in key order.
fn scalars(s: &Subject<'_>, keys: &[String]) -> Vec<String> {
    keys.iter()
        .filter(|k| matches!(s.get(k), Some(Entry::Image(i)) if i.kind == Kind::Scalar))
        .cloned()
        .collect()
}

/// A copy of `x` whose frame `c` is source frame `from(c)`, or zero for `None`.
fn frames(x: &Array<'_>, from: impl Fn(usize) -> Option<usize>) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(x.dtype(), x.shape())?;
    let block = x.nbytes() / x.shape()[0].max(1);
    let (src, dst) = (x.bytes(), out.bytes_mut()?);
    for c in 0..x.shape()[0] {
        if let Some(f) = from(c) {
            dst[c * block..(c + 1) * block].copy_from_slice(&src[f * block..(f + 1) * block]);
        }
    }
    Ok(out)
}

fn replace(s: &mut Subject<'_>, key: &str, data: Array<'static>) -> Result<()> {
    let affine = *s.image(key)?.affine();
    let img = Image::new(data, Some(affine), Kind::Scalar, Domain::Image)?;
    s.insert(key.to_owned(), Entry::Image(img));
    Ok(())
}

pub struct PhaseShift {
    pub max_shift: i64,
    pub keys: Vec<String>,
    pub include_zero: bool,
    pub given: Option<i64>,
}

impl Stage for PhaseShift {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.max_shift == 0 {
            return Ok(());
        }
        let mut shift = match self.given {
            Some(v) => v,
            None => {
                let span = (2 * self.max_shift + 1) as u64;
                ctx.below("PhaseShiftTransform", span, 1)?[0] as i64 - self.max_shift
            }
        };
        if shift == 0 && !self.include_zero {
            shift = 1;
        }
        for key in scalars(s, &self.keys) {
            let x = s.image(&key)?.data();
            let n = x.shape()[0] as i64;
            let out = frames(
                x,
                |c| Some((c as i64 - shift).rem_euclid(n.max(1)) as usize),
            )?;
            replace(s, &key, out)?;
        }
        s.insert("phase_shift_applied".into(), Entry::Meta(Meta::Int(shift)));
        Ok(())
    }
}

pub struct TemporalFlip {
    pub p: f64,
    pub keys: Vec<String>,
    /// The owner's `torch.rand(1)` (parity).
    pub given: Option<f64>,
}

impl Stage for TemporalFlip {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let u = match self.given {
            Some(u) => u,
            None => ctx.uniform("TemporalFlipTransform", 1, 0.0, 1.0)?[0],
        };
        if u >= self.p {
            return Ok(());
        }
        for key in scalars(s, &self.keys) {
            let x = s.image(&key)?.data();
            let n = x.shape()[0];
            let out = frames(x, |c| Some(n - 1 - c))?;
            replace(s, &key, out)?;
        }
        s.insert(
            "temporal_flip_applied".into(),
            Entry::Meta(Meta::Bool(true)),
        );
        Ok(())
    }
}

pub struct FrameDropout {
    pub rate: f64,
    pub keys: Vec<String>,
    pub only_input: bool,
    /// The owner's keep mask (parity).
    pub given: Option<Vec<bool>>,
}

impl Stage for FrameDropout {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.rate == 0.0 {
            return Ok(());
        }
        let input = "input".to_string();
        if scalars(s, std::slice::from_ref(&input)).is_empty() {
            return Ok(());
        }
        let n = s.image("input")?.data().shape()[0];
        let keep = match &self.given {
            Some(k) => k.clone(),
            None => {
                let u = ctx.uniform("FrameDropoutTransform", n, 0.0, 1.0)?;
                let mut k: Vec<bool> = u.iter().map(|&v| v >= self.rate).collect();
                if !k.iter().any(|&v| v) {
                    k[ctx.below("FrameDropoutTransform", n as u64, 1)?[0] as usize] = true;
                }
                k
            }
        };
        let keys = if self.only_input {
            vec![input]
        } else {
            self.keys.clone()
        };
        for key in scalars(s, &keys) {
            let x = s.image(&key)?.data();
            if x.shape()[0] != keep.len() {
                return Err(Error::Index(format!(
                    "The shape of the mask [{}] at index 0 does not match the shape of the \
                     indexed tensor [{}] at index 0",
                    keep.len(),
                    x.shape()[0]
                )));
            }
            let out = frames(x, |c| keep[c].then_some(c))?;
            replace(s, &key, out)?;
        }
        let m = keep.into_iter().map(Meta::Bool).collect();
        s.insert("frame_dropout_mask".into(), Entry::Meta(Meta::List(m)));
        Ok(())
    }
}
