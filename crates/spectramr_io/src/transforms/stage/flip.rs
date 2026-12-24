//! `Flip` and `RandomFlip` (`data/volumes/flip.py`): every selected image (scalar or label) is
//! reversed along the spatial axes by the byte gather of `transforms::spatial`. `RandomFlip`
//! draws three uniforms (`"RandomFlip"`), flips the axes whose draw is below
//! `flip_probability`, and records its twin `Flip(axes)`; no axis drawn leaves the subject as it
//! was, without a record. Peak memory: one output image at a time.

use super::super::super::core::error::Result;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::spatial::flip;
use super::crop_pad::gathered;
use super::planned::{Twin, twin_call};
use super::{Drawn, ItemDesc, Planned, Select, Stage, StageCtx, put};

/// `x` reversed along spatial `axes` (0, 1, 2), in a new buffer of its dtype.
pub fn flipped(x: &Array<'_>, axes: &[usize], threads: usize) -> Result<Array<'static>> {
    let fill = vec![0u8; x.itemsize()];
    gathered(x, flip(x.shape(), axes)?, &fill, threads)
}

pub struct Flip {
    pub axes: Vec<usize>,
    pub select: Select,
}

impl Stage for Flip {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, false)
    }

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

impl RandomFlip {
    /// One item's draws and the `Flip` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<Flip>>> {
        let u = ctx.uniform("RandomFlip", 3, 0.0, 1.0)?;
        let axes: Vec<usize> = (0..3)
            .filter(|&i| self.flip_probability > u[i] && self.axes.contains(&i))
            .collect();
        if axes.is_empty() {
            return Ok(None);
        }
        let ints = axes.iter().map(|&a| Meta::Int(a as i64)).collect();
        Ok(Some(Twin {
            name: "Flip",
            images: item.names(&self.select, false),
            drawn: vec![("axes".into(), Meta::Tuple(ints))],
            fixed: Vec::new(),
            stage: Flip {
                axes,
                select: self.select.clone(),
            },
        }))
    }
}

impl Stage for RandomFlip {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(twin_call(self.twin(item, ctx)?, item))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        match self.twin(&ItemDesc::of(s), ctx)? {
            Some(twin) => twin.run(self.record, s, ctx),
            None => Ok(()),
        }
    }
}
