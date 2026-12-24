//! `CoilCombineTransform`'s one stage, built from the options its shell derives (`_plane_options`)
//! and mounted in one of two places (section 6 of the data-layer ruling):
//!
//! - `mount: chain`, the mid-chain combine (`combine.rs`): the public constructor options plus the
//!   rules the shell resolves, `real_input` and `pairing`, at `precision: single`.
//! - `mount: head`, the dataset's coil processing as the first stage (`coil_head.rs`): `method` is
//!   the legacy mode or `composable` with the `combine`, `domain` and `channels` axes, and
//!   `served` declares the domain the source serves (`kspace`, or `by_image_key` with
//!   `image_key` naming the dataset's image-read key); at
//!   `precision: plan` (`precision_mode`, `compute`) with `real_input:
//!   odd_channels_are_magnitudes`.
//!
//! An option of the other mount is never read, so `Args::finish` refuses it by name. The derived
//! options are not user knobs: the row lists only the public ones in `plane_table()`.
//! Peak memory: the key list.

use super::super::super::coils::kspace::Pairing;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::names::named;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::Subject;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::geometry::IDENTITY;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::Meta;
use super::super::stage::{ItemDesc, Published, Stage, StageCtx, StageSpec};
use super::coil_head::{CoilHead, HeadMode, Served};
use super::coil_head_axes::Axes;
use super::coil_head_phase_ref::{PhaseRef, SUPPORT};
use super::combine::{CoilCombine, Method, RealInput};

/// The row's stage: the combine at one of its two mounts.
pub enum CoilStage {
    Chain(CoilCombine),
    Head(CoilHead),
}

impl Stage for CoilStage {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        match self {
            CoilStage::Chain(c) => c.apply(s, ctx),
            CoilStage::Head(h) => h.apply(s, ctx),
        }
    }

    /// The acquired-line label a device call adds has the identity affine, as the host's.
    fn publish(&self, _item: &ItemDesc<'_>) -> Result<Published> {
        let labels = match self {
            CoilStage::Head(h) => h.phase_ref.as_ref().is_some_and(|p| p.pe_last.is_some()),
            CoilStage::Chain(_) => false,
        };
        let label = labels.then(|| (SUPPORT.to_owned(), IDENTITY));
        Ok(Published {
            affines: label.into_iter().collect(),
            entries: Vec::new(),
        })
    }

    /// The head treats every key in `keys` alike.
    fn once(&self, _item: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        match self {
            CoilStage::Head(h) if twins.iter().all(|t| h.keys.contains(t)) => {
                twins.first().cloned()
            }
            _ => None,
        }
    }
}

fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

fn err(e: Error) -> Refusal {
    value(e.to_string())
}

fn chain(a: &Args<'_>, pairing: Pairing, real: &str) -> std::result::Result<CoilStage, Refusal> {
    let method = match a.text("method")? {
        "rss" => Method::Rss,
        "rss_image" => Method::RssImage,
        "rss_per_channel" => Method::RssPerChannel,
        "sense" => Method::Sense,
        other => return Err(value(format!("Unknown method: {other}"))),
    };
    let real_input = named(&RealInput::NAMES, real).ok_or_else(|| {
        let valid: Vec<&str> = RealInput::NAMES.iter().map(|(n, _)| *n).collect();
        value(format!("_real_input {real:?} is not one of {valid:?}"))
    })?;
    Ok(CoilStage::Chain(CoilCombine {
        method,
        keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
        sensitivity_key: a.text("sensitivity_key")?.to_owned(),
        groups: usize::try_from(a.int("channel_groups")?)
            .map_err(|_| a.wrong_value("channel_groups"))?,
        real_input,
        pairing,
    }))
}

fn head(a: &Args<'_>, pairing: Pairing, real: &str) -> std::result::Result<CoilStage, Refusal> {
    let mode = match a.text("method")? {
        "composable" => HeadMode::Axes(
            Axes::parse(
                a.text("combine")?,
                a.text("domain")?,
                a.text("channels")?,
                pairing,
            )
            .map_err(err)?,
        ),
        m => HeadMode::parse(m, pairing).map_err(err)?,
    };
    if real != RealInput::HEAD.0 {
        return Err(value(format!(
            "_real_input {real:?}: the head mount reads {:?} only",
            RealInput::HEAD.0
        )));
    }
    let compute = match a.optional("compute")? {
        None | Some(Meta::None) => None,
        Some(Meta::Str(n)) => Some(n.as_str()),
        Some(_) => return Err(a.wrong_value("compute")),
    };
    let plan = PrecisionPlan::named(a.text("precision_mode")?, compute).map_err(err)?;
    let layout_key = match a.optional("layout_key")? {
        None | Some(Meta::None) => None,
        Some(Meta::Str(k)) => Some(k.clone()),
        Some(_) => return Err(a.wrong_value("layout_key")),
    };
    if layout_key.is_some() && mode != HeadMode::RssImage {
        return Err(value(
            "CoilCombineTransform layout_key reduces coil-major groups under method 'rss_image' \
             only"
                .into(),
        ));
    }
    let divisors = super::coil_head_scale::parse(a, mode)?;
    // The scaled path combines each key whole: one divisor per key has no meaning per group.
    if layout_key.is_some() && !divisors.is_empty() {
        return Err(value(
            "CoilCombineTransform takes layout_key or divisors, not both".into(),
        ));
    }
    Ok(CoilStage::Head(CoilHead {
        mode,
        keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
        served: served(a)?,
        plan,
        phase_ref: PhaseRef::parse(a, mode)?,
        divisors,
        layout_key,
    }))
}

/// The head's declared domain; `image_key` is read only by `by_image_key`.
fn served(a: &Args<'_>) -> std::result::Result<Served, Refusal> {
    match a.text("served")? {
        k @ ("kspace" | "image") if a.optional("image_key")?.is_some() => Err(value(format!(
            "CoilCombineTransform served '{k}' reads no image_key; it is read only by \
             'by_image_key'"
        ))),
        "kspace" => Ok(Served::KSpace),
        "image" => Ok(Served::Image),
        "by_image_key" => Ok(Served::ByImageKey(a.text("image_key")?.to_owned())),
        other => Err(value(format!(
            "CoilCombineTransform served {other:?}: one of {:?}",
            Served::NAMES
        ))),
    }
}

impl StageSpec for CoilStage {
    const SPEC: Spec = Spec {
        name: "CoilCombineTransform",
        options: &[
            Opt::required("method", Ty::Text),
            Opt::required("keys", Ty::Texts),
            Opt::required("real_input", Ty::Text),
            Opt::required("pairing", Ty::Text),
            Opt::required("mount", Ty::Text),
            Opt::required("precision", Ty::Text),
            Opt::optional("sensitivity_key", Ty::Text),
            Opt::optional("channel_groups", Ty::Int),
            Opt::optional("served", Ty::Text),
            Opt::optional("image_key", Ty::Text),
            Opt::optional("precision_mode", Ty::Text),
            Opt::optional("compute", Ty::Maybe(&Ty::Text)),
            Opt::optional("combine", Ty::Text),
            Opt::optional("domain", Ty::Text),
            Opt::optional("channels", Ty::Text),
            Opt::optional("reference", Ty::Text),
            Opt::optional("layout_key", Ty::Maybe(&Ty::Text)),
            Opt::optional("split_key", Ty::Text),
            Opt::optional("self_referenced", Ty::Texts),
            Opt::optional("phase_encode_axis", Ty::Maybe(&Ty::Int)),
            Opt::optional("divisors", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let (mount, precision) = (a.text("mount")?, a.text("precision")?);
        let real = a.text("real_input")?;
        let pairing = Pairing::parse(a.text("pairing")?).map_err(err)?;
        match (mount, precision) {
            ("chain", "single") => chain(a, pairing, real),
            ("head", "plan") => head(a, pairing, real),
            ("chain", p) => Err(value(format!(
                "CoilCombineTransform mount 'chain' reads precision 'single', got {p:?}"
            ))),
            ("head", p) => Err(value(format!(
                "CoilCombineTransform mount 'head' reads precision 'plan', got {p:?}"
            ))),
            (m, _) => Err(value(format!(
                "CoilCombineTransform mount {m:?}: one of 'chain', 'head'"
            ))),
        }
    }
}
