//! The two branches of `_ResampleToReferenceTransform` (`resample_to_reference.py`) that replace
//! an image: a same-shape image with a far affine takes the reference affine (`:84-89`), and a
//! different-shape one is centre-cropped (start `excess // 2`) and zero-padded (`deficit // 2`
//! first) to the reference shape before taking it (`:146-151`). Both rebuild it as a `ScalarImage`
//! moved last (`remove_image` + `add_image`), so a `LabelMap` becomes a `ScalarImage` (owner's
//! behaviour, kept). The shell walks the images, decides the branch with the owner's affine test
//! and runs the affine-aware branch as the plane `Resample`. Bitwise in every dtype.
//! Peak memory: the cropped and the padded image (the same-shape branch clones the data once).
//! SIMD: none; crop and pad are row copies (no SIMD variant).

use super::super::super::core::error::Result;
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::crop_pad::{cropped, padded};
use super::super::stage::{Stage, StageCtx, StageSpec};

pub struct ResampleToReference {
    pub name: String,
    pub reference: String,
    /// `False`: the same-shape branch (affine only).
    pub crop_pad: bool,
}

impl StageSpec for ResampleToReference {
    const SPEC: Spec = Spec {
        name: "_ResampleToReferenceTransform",
        options: &[
            Opt::required("name", Ty::Text),
            Opt::required("reference", Ty::Text),
            Opt::required("crop_pad", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(ResampleToReference {
            name: a.text("name")?.to_owned(),
            reference: a.text("reference")?.to_owned(),
            crop_pad: a.flag("crop_pad")?,
        })
    }
}

/// Per spatial axis, the owner's `(crop start, crop end, pad low, pad high)` from `cur` to `tgt`.
pub fn plan(cur: [usize; 3], tgt: [usize; 3]) -> ([usize; 6], [usize; 6]) {
    let (mut crop, mut pad) = ([0; 6], [0; 6]);
    for a in 0..3 {
        if cur[a] > tgt[a] {
            let excess = cur[a] - tgt[a];
            (crop[2 * a], crop[2 * a + 1]) = (excess / 2, excess - excess / 2);
        } else {
            let deficit = tgt[a] - cur[a];
            (pad[2 * a], pad[2 * a + 1]) = (deficit / 2, deficit - deficit / 2);
        }
    }
    (crop, pad)
}

impl Stage for ResampleToReference {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let r = s.image(&self.reference)?;
        let (affine, shape) = (*r.affine(), r.spatial_shape());
        let image = s.image(&self.name)?;
        let mut data = image.data().clone();
        if self.crop_pad {
            let (crop, pad) = plan(image.spatial_shape(), shape);
            if crop.iter().any(|&v| v > 0) {
                data = cropped(&data, crop, ctx.threads)?;
            }
            if pad.iter().any(|&v| v > 0) {
                data = padded(&data, pad, PadMode::Constant, 0.0, ctx.threads)?;
            }
        }
        let image = Image::new(data, Some(affine), Kind::Scalar, Domain::Image)?;
        s.reinsert(&self.name, Entry::Image(image));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::core::dtype::DType;
    use super::super::super::super::sample::array::Array;
    use super::super::super::super::sample::subject::Meta;
    use super::super::super::stage::{Missing, StageCtx};
    use super::super::super::stage_kinds::row;
    use super::*;

    fn subject(a: [usize; 4], b: [usize; 4]) -> Subject<'static> {
        let img = |s: [usize; 4]| {
            let n = s.iter().product::<usize>();
            let v: Vec<i16> = (0..n as i16).collect();
            let x = Array::owned(&s, v).unwrap();
            Entry::Image(Image::new(x, None, Kind::Label, Domain::Image).unwrap())
        };
        Subject::new(vec![("input".into(), img(a)), ("seg".into(), img(b))]).unwrap()
    }

    fn apply(s: &mut Subject<'static>, name: &str) -> Result<()> {
        let stage = ResampleToReference {
            name: name.into(),
            reference: "input".into(),
            crop_pad: true,
        };
        stage.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
    }

    fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
        items
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect()
    }

    #[test]
    fn the_table_row_builds_the_stage_from_its_options_and_refuses_the_rest() {
        let r = row("_ResampleToReferenceTransform").unwrap();
        let (spec, build) = (r.spec.unwrap(), r.build.as_ref().unwrap().make);
        let all = [
            ("name", Meta::Str("seg".into())),
            ("reference", Meta::Str("input".into())),
            ("crop_pad", Meta::Bool(true)),
        ];
        let g = given(&all);
        let args = Args::new(spec, &g).unwrap();
        let stage = build(&args).unwrap();
        args.finish().unwrap();
        let mut s = subject([1, 3, 2, 2], [1, 5, 4, 2]);
        stage
            .apply(&mut s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
            .unwrap();
        assert_eq!(s.image("seg").unwrap().data().shape(), &[1, 3, 2, 2]);
        let mut extra = given(&all);
        extra.push(("mode".into(), Meta::Int(1)));
        assert!(
            Args::new(spec, &extra)
                .unwrap_err()
                .to_string()
                .contains(r#"no option "mode""#)
        );
        let short = given(&all[..2]);
        assert!(
            Args::new(spec, &short)
                .unwrap_err()
                .to_string()
                .contains("crop_pad is required")
        );
    }

    #[test]
    fn plan_is_the_owners_floor_halves() {
        let (crop, pad) = plan([9, 4, 5], [6, 8, 5]);
        assert_eq!(crop, [1, 2, 0, 0, 0, 0]);
        assert_eq!(pad, [0, 0, 2, 2, 0, 0]);
        assert_eq!(
            plan([7, 3, 0], [4, 6, 2]),
            ([1, 2, 0, 0, 0, 0], [0, 0, 1, 2, 1, 1])
        );
    }

    #[test]
    fn zero_size_axes_and_a_missing_name_are_handled() {
        let mut s = subject([1, 3, 0, 2], [1, 5, 4, 0]);
        apply(&mut s, "seg").unwrap();
        let seg = s.image("seg").unwrap();
        assert_eq!(seg.data().shape(), &[1, 3, 0, 2]);
        assert_eq!((seg.kind, seg.data().dtype()), (Kind::Scalar, DType::I16));
        assert_eq!(s.keys().collect::<Vec<_>>(), ["input", "seg"]);
        let mut s = subject([1, 2, 2, 2], [1, 3, 1, 2]);
        assert!(apply(&mut s, "missing").is_err());
    }
}
