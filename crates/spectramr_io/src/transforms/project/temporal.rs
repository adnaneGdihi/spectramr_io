//! The cine augmentations of `data/transforms/temporal_aug.py` on the frame (channel) axis, as
//! byte moves in any dtype: `PhaseShiftTransform` (`torch.roll`), `TemporalFlipTransform`
//! (`torch.flip`), `FrameDropoutTransform` (dropped frames set to zero). Each keyed image that is
//! a scalar image is replaced by a new scalar image with its affine (no metadata), in place, and
//! the stage's stamp is written. Draws: the stage's streams (`PhaseShiftTransform`,
//! `TemporalFlipTransform`, `FrameDropoutTransform`), or the values a caller replays for them
//! (`shift`, `u`, `keep`; the owner's, for the bitwise parity). A replayed value stands for one
//! counter draw; `keep` stands for the uniforms, and the fresh path's second draw (a frame picked
//! when every frame dropped) is not counted when `keep` is replayed.
//! Built from the shells' `_plane_options`. Peak memory: one output image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Planned, Stage, StageCtx, StageSpec};

fn keys_of(a: &Args<'_>) -> std::result::Result<Vec<String>, Refusal> {
    Ok(a.texts("image_keys")?
        .into_iter()
        .map(str::to_owned)
        .collect())
}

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

impl Stage for PhaseShift {
    fn planned(&self) -> Planned {
        Planned::Refused("its draws have no device plan")
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.max_shift == 0 {
            return Ok(());
        }
        const OP: &str = "PhaseShiftTransform";
        let mut shift = match ctx.replayed_as::<i64>(OP, "shift", 1)? {
            Some(v) => v,
            None => {
                let span = (2 * self.max_shift + 1) as u64;
                ctx.below(OP, span, 1)?[0] as i64 - self.max_shift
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

impl Stage for TemporalFlip {
    fn planned(&self) -> Planned {
        Planned::Refused("its draws have no device plan")
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        const OP: &str = "TemporalFlipTransform";
        let u = match ctx.replayed_as::<f64>(OP, "u", 1)? {
            Some(u) => u,
            None => ctx.uniform(OP, 1, 0.0, 1.0)?[0],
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

impl Stage for FrameDropout {
    fn planned(&self) -> Planned {
        Planned::Refused("its draws have no device plan")
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.rate == 0.0 {
            return Ok(());
        }
        let input = "input".to_string();
        if scalars(s, std::slice::from_ref(&input)).is_empty() {
            return Ok(());
        }
        let n = s.image("input")?.data().shape()[0];
        const OP: &str = "FrameDropoutTransform";
        let keep = match ctx.replayed_as::<Vec<bool>>(OP, "keep", 1)? {
            Some(k) => k,
            None => {
                let u = ctx.uniform(OP, n, 0.0, 1.0)?;
                let mut k: Vec<bool> = u.iter().map(|&v| v >= self.rate).collect();
                if !k.iter().any(|&v| v) {
                    k[ctx.below(OP, n as u64, 1)?[0] as usize] = true;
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
