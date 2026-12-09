//! `Resize` and `RandomAnisotropy` built from their shells' options.
//! Peak memory: the options.

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::resample::{RandomAnisotropy, Resize};
use super::{SELECT_OPTIONS, StageSpec, select_of};

impl StageSpec for Resize {
    const SPEC: Spec = Spec {
        name: "Resize",
        options: &[
            Opt::required("target_shape", Ty::Ints),
            Opt::required("image_interpolation", Ty::Text),
            Opt::required("label_interpolation", Ty::Text),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let [x, y, z] = a.ints("target_shape")?[..] else {
            return Err(a.wrong_value("target_shape"));
        };
        Ok(Resize {
            target: [x, y, z],
            image_interp: a.text("image_interpolation")?.to_owned(),
            label_interp: a.text("label_interpolation")?.to_owned(),
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for RandomAnisotropy {
    const SPEC: Spec = Spec {
        name: "RandomAnisotropy",
        options: &[
            Opt::required("axes", Ty::Ints),
            Opt::required("downsampling_range", Ty::Any),
            Opt::required("image_interpolation", Ty::Text),
            Opt::required("scalars_only", Ty::Bool),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let axes = a
            .ints("axes")?
            .into_iter()
            .map(|i| usize::try_from(i).map_err(|_| a.wrong_value("axes")))
            .collect::<Result<_, _>>()?;
        Ok(RandomAnisotropy {
            axes,
            range: a.range("downsampling_range")?,
            image_interp: a.text("image_interpolation")?.to_owned(),
            scalars_only: a.flag("scalars_only")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

#[cfg(test)]
#[path = "resample_spec_tests.rs"]
mod tests;
