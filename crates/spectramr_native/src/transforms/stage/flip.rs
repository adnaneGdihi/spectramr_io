//! `Flip` and `RandomFlip` (`data/volumes/flip.py`): every selected image (scalar or label) is
//! reversed along the spatial axes by the byte gather of `transforms::spatial`. `RandomFlip`
//! draws three uniforms (`"RandomFlip"`), flips the axes whose draw is below
//! `flip_probability`, and records its twin `Flip(axes)`; no axis drawn leaves the subject as it
//! was, without a record. Peak memory: one output image at a time.

use super::super::super::core::error::Result;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::spatial::{flip, gather_bytes, out_shape};
use super::{Select, Stage, StageCtx, put};

/// `x` reversed along spatial `axes` (0, 1, 2), in a new buffer of its dtype.
pub fn flipped(x: &Array<'_>, axes: &[usize], threads: usize) -> Result<Array<'static>> {
    let maps = flip(x.shape(), axes)?;
    let shape = out_shape(&maps);
    let mut out = Array::zeros_of(x.dtype(), &shape)?;
    let fill = vec![0u8; x.itemsize()];
    gather_bytes(
        x.bytes(),
        x.itemsize(),
        x.shape(),
        &maps,
        &fill,
        out.bytes_mut()?,
        threads,
    )?;
    Ok(out)
}

pub struct Flip {
    pub axes: Vec<usize>,
    pub select: Select,
}

impl Stage for Flip {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, false) {
            let out = flipped(s.image(&name)?.data(), &self.axes, ctx.threads)?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomFlip {
    pub axes: Vec<usize>,
    pub flip_probability: f64,
    pub select: Select,
    /// The twin's record (`parse_input` of the random transform).
    pub record: bool,
}

impl Stage for RandomFlip {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let u = ctx.uniform("RandomFlip", 3, 0.0, 1.0)?;
        let axes: Vec<usize> = (0..3)
            .filter(|&i| self.flip_probability > u[i] && self.axes.contains(&i))
            .collect();
        if axes.is_empty() {
            return Ok(());
        }
        let twin = Flip {
            axes: axes.clone(),
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let axes = axes.into_iter().map(|a| Meta::Int(a as i64)).collect();
            s.add_stage("Flip", vec![("axes".into(), Meta::Tuple(axes))]);
        }
        Ok(())
    }
}
