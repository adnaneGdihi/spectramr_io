//! The cine augmentations of `data/transforms/temporal_aug.py` on the frame (channel) axis, as
//! byte moves in any dtype: `PhaseShiftTransform` (`torch.roll`), `TemporalFlipTransform`
//! (`torch.flip`), `FrameDropoutTransform` (dropped frames set to zero). Each keyed image that is
//! a scalar image is replaced by a new scalar image with its affine (no metadata), in place, and
//! the stage's stamp is written (`frame_moves`). Draws: the stage's streams (`PhaseShiftTransform`,
//! `TemporalFlipTransform`, `FrameDropoutTransform`), or the values a caller replays for them
//! (`shift`, `u`, `keep`; the owner's, for the bitwise parity). A replayed value stands for one
//! counter draw; `keep` stands for the uniforms, and the fresh path's second draw (a frame picked
//! when every frame dropped) is not counted when `keep` is replayed.
//! Built from the shells' `_plane_options`. Peak memory: one output image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::image::Kind;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::stage::{Drawn, ItemDesc, Planned, Stage, StageCtx, StageSpec};
use super::frame_moves::{Moves, masked, reversed, rolled};

fn keys_of(a: &Args<'_>) -> std::result::Result<Vec<String>, Refusal> {
    Ok(a.texts("image_keys")?
        .into_iter()
        .map(str::to_owned)
        .collect())
}

pub struct PhaseShift {
    pub max_shift: i64,
    pub keys: Vec<String>,
    pub include_zero: bool,
}

impl StageSpec for PhaseShift {
    const SPEC: Spec = Spec {
        name: "PhaseShiftTransform",
        options: &[
            Opt::required("max_shift", Ty::Int),
            Opt::required("image_keys", Ty::Texts),
            Opt::required("include_zero", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        // A negative value would wrap the draw span `2 m + 1`; the owner refuses it at construction.
        let max_shift = a.int("max_shift")?;
        if max_shift < 0 {
            return Err(Refusal::owner(Class::Value, "max_shift must be >= 0"));
        }
        Ok(PhaseShift {
            max_shift,
            keys: keys_of(a)?,
            include_zero: a.flag("include_zero")?,
        })
    }
}

impl PhaseShift {
    /// The shift of the draw `d` in `[0, 2 max_shift]`.
    pub(crate) fn shift(&self, d: u64) -> i64 {
        match d as i64 - self.max_shift {
            0 if !self.include_zero => 1,
            shift => shift,
        }
    }

    fn moves(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Moves>> {
        if self.max_shift == 0 {
            return Ok(None);
        }
        const OP: &str = "PhaseShiftTransform";
        let shift = match ctx.replayed_as::<i64>(OP, "shift", 1)? {
            Some(0) if !self.include_zero => 1,
            Some(v) => v,
            None => self.shift(ctx.below(OP, (2 * self.max_shift + 1) as u64, 1)?[0]),
        };
        let stamp = ("phase_shift_applied", Meta::Int(shift));
        Moves::of(item, &self.keys, stamp, |n| Ok(rolled(n, shift))).map(Some)
    }
}

impl Stage for PhaseShift {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(self.moves(item, ctx)?.map_or(Drawn::Skip, Moves::drawn))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let moves = self.moves(&ItemDesc::of(s), ctx)?;
        moves.map_or(Ok(()), |m| m.apply(s))
    }
}

pub struct TemporalFlip {
    pub p: f64,
    pub keys: Vec<String>,
}

impl StageSpec for TemporalFlip {
    const SPEC: Spec = Spec {
        name: "TemporalFlipTransform",
        options: &[
            Opt::required("p", Ty::Number),
            Opt::required("image_keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(TemporalFlip {
            p: a.number("p")?,
            keys: keys_of(a)?,
        })
    }
}

impl TemporalFlip {
    fn moves(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Moves>> {
        const OP: &str = "TemporalFlipTransform";
        let u = match ctx.replayed_as::<f64>(OP, "u", 1)? {
            Some(u) => u,
            None => ctx.uniform(OP, 1, 0.0, 1.0)?[0],
        };
        if u >= self.p {
            return Ok(None);
        }
        let stamp = ("temporal_flip_applied", Meta::Bool(true));
        Moves::of(item, &self.keys, stamp, |n| Ok(reversed(n))).map(Some)
    }
}

impl Stage for TemporalFlip {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(self.moves(item, ctx)?.map_or(Drawn::Skip, Moves::drawn))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let moves = self.moves(&ItemDesc::of(s), ctx)?;
        moves.map_or(Ok(()), |m| m.apply(s))
    }
}

pub struct FrameDropout {
    pub rate: f64,
    pub keys: Vec<String>,
    pub only_input: bool,
}

impl StageSpec for FrameDropout {
    const SPEC: Spec = Spec {
        name: "FrameDropoutTransform",
        options: &[
            Opt::required("dropout_rate", Ty::Number),
            Opt::required("image_keys", Ty::Texts),
            Opt::required("only_input", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(FrameDropout {
            rate: a.number("dropout_rate")?,
            keys: keys_of(a)?,
            only_input: a.flag("only_input")?,
        })
    }
}

impl FrameDropout {
    /// Which frames the uniforms `u` keep.
    pub(crate) fn kept(&self, u: &[f64]) -> Vec<bool> {
        u.iter().map(|&v| v >= self.rate).collect()
    }

    fn moves(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Moves>> {
        let input = item.image("input").filter(|i| i.kind == Kind::Scalar);
        let (Some(input), true) = (input, self.rate != 0.0) else {
            return Ok(None);
        };
        let n = input.shape[0];
        const OP: &str = "FrameDropoutTransform";
        let keep = match ctx.replayed_as::<Vec<bool>>(OP, "keep", 1)? {
            Some(k) => k,
            None => {
                let mut k = self.kept(&ctx.uniform(OP, n, 0.0, 1.0)?);
                if !k.contains(&true) {
                    k[ctx.below(OP, n as u64, 1)?[0] as usize] = true;
                }
                k
            }
        };
        let only = ["input".to_string()];
        let keys = if self.only_input {
            &only
        } else {
            &self.keys[..]
        };
        let mask = keep.iter().map(|&k| Meta::Bool(k)).collect();
        let stamp = ("frame_dropout_mask", Meta::List(mask));
        let table = |n: usize| {
            if n != keep.len() {
                return Err(Error::Index(format!(
                    "The shape of the mask [{}] at index 0 does not match the shape of the \
                     indexed tensor [{n}] at index 0",
                    keep.len()
                )));
            }
            Ok(masked(&keep))
        };
        Moves::of(item, keys, stamp, table).map(Some)
    }
}

impl Stage for FrameDropout {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(self.moves(item, ctx)?.map_or(Drawn::Skip, Moves::drawn))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let moves = self.moves(&ItemDesc::of(s), ctx)?;
        moves.map_or(Ok(()), |m| m.apply(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built(max_shift: i64) -> std::result::Result<PhaseShift, Refusal> {
        let given = vec![
            ("max_shift".to_owned(), Meta::Int(max_shift)),
            (
                "image_keys".to_owned(),
                Meta::List(vec![Meta::Str("input".into())]),
            ),
            ("include_zero".to_owned(), Meta::Bool(true)),
        ];
        PhaseShift::build(&Args::new(&PhaseShift::SPEC, &given)?)
    }

    #[test]
    fn a_negative_max_shift_is_refused_with_the_owners_text() {
        for m in [-1, i64::MIN] {
            match built(m) {
                Err(Refusal::Owner {
                    class: Class::Value,
                    text,
                }) => assert_eq!(text, "max_shift must be >= 0"),
                Err(e) => panic!("max_shift={m}: wrong refusal {e}"),
                Ok(_) => panic!("max_shift={m} was accepted"),
            }
        }
        for m in [0, 1, 4] {
            assert_eq!(built(m).map(|p| p.max_shift).ok(), Some(m));
        }
    }
}
