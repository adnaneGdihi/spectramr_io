//! `CoilSubset`, `CoilDropout` and `RetrospectiveImageUndersampling` built from the options their
//! shells derive (`_plane_options`): the constructor's options plus `non_coil_keys` (the owner's
//! `NON_COIL_KEYS`). Their draws are not options: `CoilDropout.keep` and
//! `RetrospectiveImageUndersampling.mask` are replayed through the draw scope.
//! Peak memory: the option lists.

use super::super::super::core::error::Result;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Subject;
use super::super::stage::{Drawn, ItemDesc, Planned, Stage, StageCtx, StageSpec};
use super::coils::{CoilKeep, Rule};
use super::undersample::ImageUndersampling;

fn owned(v: Vec<&str>) -> Vec<String> {
    v.into_iter().map(str::to_owned).collect()
}

fn index(a: &Args<'_>, k: &'static str, v: i64) -> std::result::Result<usize, Refusal> {
    usize::try_from(v).map_err(|_| a.wrong_value(k))
}

/// `CoilSubset`'s stage.
pub struct CoilSubsetStage(pub CoilKeep);
/// `CoilDropout`'s stage.
pub struct CoilDropoutStage(pub CoilKeep);

impl Stage for CoilSubsetStage {
    fn planned(&self) -> Planned {
        self.0.planned()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        self.0.draw(item, ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.0.apply(s, ctx)
    }
}

impl Stage for CoilDropoutStage {
    fn planned(&self) -> Planned {
        self.0.planned()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        self.0.draw(item, ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.0.apply(s, ctx)
    }
}

impl StageSpec for CoilSubsetStage {
    const SPEC: Spec = Spec {
        name: "CoilSubset",
        options: &[
            Opt::required("keep", Ty::Ints),
            Opt::required("reference", Ty::Text),
            Opt::required("non_coil_keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let keep = a
            .ints("keep")?
            .into_iter()
            .map(|i| index(a, "keep", i))
            .collect::<std::result::Result<_, _>>()?;
        Ok(CoilSubsetStage(CoilKeep {
            rule: Rule::Subset(keep),
            full_reference: a.text("reference")? == "full",
            non_coil: owned(a.texts("non_coil_keys")?),
        }))
    }
}

impl StageSpec for CoilDropoutStage {
    const SPEC: Spec = Spec {
        name: "CoilDropout",
        options: &[
            Opt::required("probability", Ty::Number),
            Opt::required("min_coils", Ty::Int),
            Opt::required("non_coil_keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let min_coils = index(a, "min_coils", a.int("min_coils")?)?;
        Ok(CoilDropoutStage(CoilKeep {
            rule: Rule::Dropout {
                probability: a.number("probability")?,
                min_coils,
            },
            full_reference: false,
            non_coil: owned(a.texts("non_coil_keys")?),
        }))
    }
}

impl StageSpec for ImageUndersampling {
    const SPEC: Spec = Spec {
        name: "RetrospectiveImageUndersampling",
        options: &[
            Opt::required("acceleration", Ty::Number),
            Opt::required("center_fraction", Ty::Number),
            Opt::required("mask_type", Ty::Text),
            Opt::required("image_key", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(ImageUndersampling {
            acceleration: a.number("acceleration")?,
            center_fraction: a.number("center_fraction")?,
            mask_type: a.text("mask_type")?.to_owned(),
            image_key: a.text("image_key")?.to_owned(),
        })
    }
}
