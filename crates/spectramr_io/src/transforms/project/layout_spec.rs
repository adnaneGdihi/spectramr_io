//! `ForegroundMaskExtractor`, `ComplexToRealTransform`, `CoordinateGridTransform`,
//! `SlabToChannel`, `SelectMiddleSlice` and `_EnsureMinimumSpatialSize` built from the options
//! their shells derive (`_plane_options`). `flatten_when` is derived (the shell's
//! `_flatten_when` class attribute), so these `shell` rows list nothing in `plane_table()` and a
//! plan naming it is refused.
//! Equivalence: bitwise; only where the options come from changes. Peak memory: the options.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::foreground::ForegroundMask;
use super::layout::{
    ComplexToReal, CoordinateGrid, INTERLEAVED_DTYPE, MinimumSpatialSize, SelectMiddleSlice,
    SlabToChannel,
};
use super::norm_spec::rule_of;
use super::shell_spec::owned;

impl StageSpec for ForegroundMask {
    const SPEC: Spec = Spec {
        name: "ForegroundMaskExtractor",
        options: &[
            Opt::required("source_image", Ty::Text),
            Opt::required("mask_name", Ty::Text),
            Opt::required("threshold", Ty::Number),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(ForegroundMask {
            source: a.text("source_image")?.to_owned(),
            mask_name: a.text("mask_name")?.to_owned(),
            threshold: a.number("threshold")?,
        })
    }
}

impl StageSpec for ComplexToReal {
    const SPEC: Spec = Spec {
        name: "ComplexToRealTransform",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("interleave", Ty::Bool),
            Opt::required("interleaved_dtype", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(ComplexToReal {
            keys: owned(a.texts("keys")?),
            interleave: a.flag("interleave")?,
            narrow: rule_of(
                a,
                "interleaved_dtype",
                "_interleaved_dtype",
                &INTERLEAVED_DTYPE,
            )?,
        })
    }
}

impl StageSpec for CoordinateGrid {
    const SPEC: Spec = Spec {
        name: "CoordinateGridTransform",
        options: &[
            Opt::required("enabled", Ty::Bool),
            Opt::required("normalize", Ty::Bool),
            Opt::required("include_batch_dim", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(CoordinateGrid {
            enabled: a.flag("enabled")?,
            normalize: a.flag("normalize")?,
            batch: a.flag("include_batch_dim")?,
        })
    }
}

const INCLUDE: Opt = Opt::required("include", Ty::Maybe(&Ty::Texts));

/// The `_flatten_when` names; the first tests the owner's axis (width), the second the depth.
const FLATTEN_WHEN: [&str; 2] = ["width_above_one", "depth_above_one"];

/// The image names to touch; `None` is kept so the stage raises the owner's TypeError.
fn include(a: &Args<'_>) -> Result<Option<Vec<String>>, Refusal> {
    Ok(a.maybe_texts("include")?
        .map(|v| v.into_iter().map(str::to_owned).collect()))
}

impl StageSpec for SlabToChannel {
    const SPEC: Spec = Spec {
        name: "SlabToChannel",
        options: &[INCLUDE, Opt::required("flatten_when", Ty::Text)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let v = a.text("flatten_when")?;
        let at = FLATTEN_WHEN.iter().position(|x| *x == v).ok_or_else(|| {
            Refusal::owner(
                Class::Value,
                format!("_flatten_when must be one of {FLATTEN_WHEN:?}, got {v:?}"),
            )
        })?;
        Ok(SlabToChannel {
            include: include(a)?,
            owner_axis: at == 0,
        })
    }
}

impl StageSpec for SelectMiddleSlice {
    const SPEC: Spec = Spec {
        name: "SelectMiddleSlice",
        options: &[INCLUDE],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(SelectMiddleSlice {
            include: include(a)?,
        })
    }
}

impl StageSpec for MinimumSpatialSize {
    const SPEC: Spec = Spec {
        name: "_EnsureMinimumSpatialSize",
        options: &[Opt::required("min_size", Ty::Ints)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let sizes = a
            .ints("min_size")?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| a.wrong_value("min_size"))?;
        let min = <[usize; 3]>::try_from(sizes).map_err(|_| a.wrong_value("min_size"))?;
        Ok(MinimumSpatialSize { min })
    }
}

#[cfg(test)]
#[path = "layout_spec_tests.rs"]
mod tests;
