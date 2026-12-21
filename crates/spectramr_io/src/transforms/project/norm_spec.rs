//! `ImageNormalizationTransform` and `KSpaceNormalizationTransform` built from the options their
//! shells derive (`_plane_options`): the owner spec's fields and the plane rules the shell names
//! (`_zero_std`, `_magnitude`, `_patch_dims`). Equivalence: bitwise; only where the options come
//! from changes, and each refusal keeps the text the attribute read raised.
//! Peak memory: the options.

use super::super::super::core::names::named;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, numbers_of};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::kspace_norm::KSpaceNormalization;
use super::kspace_scale::{Domain, PatchDims, ScaleSpec};
use super::normalize::{ImageNormalization, Magnitude, Strategy, ZeroStd};

/// Option `k`, one of `table`'s names; the text names the shell attribute `attr` it came from.
pub(in super::super) fn rule_of<T: Copy>(
    a: &Args<'_>,
    k: &'static str,
    attr: &str,
    table: &[(&str, T)],
) -> Result<T, Refusal> {
    let v = a.text(k)?;
    named(table, v).ok_or_else(|| {
        let valid: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
        Refusal::owner(
            Class::Value,
            format!("{attr} {v:?} is not one of {valid:?}"),
        )
    })
}

/// An error of the owner's parsers, raised as the ValueError the attribute read raised.
pub(super) fn value_error(e: impl std::fmt::Display) -> Refusal {
    Refusal::owner(Class::Value, e.to_string())
}

fn pair(a: &Args<'_>, k: &'static str) -> Result<(f64, f64), Refusal> {
    match numbers_of(a.value(k)?).as_deref() {
        Some(&[lo, hi]) => Ok((lo, hi)),
        _ => Err(a.wrong_value(k)),
    }
}

impl StageSpec for ImageNormalization {
    const SPEC: Spec = Spec {
        name: "ImageNormalizationTransform",
        options: &[
            Opt::required("strategy", Ty::Text),
            Opt::required("eps", Ty::Number),
            Opt::required("out_range", Ty::Any),
            Opt::required("percentile", Ty::Maybe(&Ty::Number)),
            Opt::required("clamp", Ty::Maybe(&Ty::Bool)),
            Opt::required("min_scale", Ty::Maybe(&Ty::Number)),
            Opt::required("source", Ty::Text),
            Opt::required("zero_std", Ty::Text),
            Opt::required("magnitude", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let eps = a.number("eps")?;
        let out_range = pair(a, "out_range")?;
        // The other strategies leave these unused; reading them here keeps `finish` from refusing them.
        for k in ["percentile", "clamp", "min_scale"] {
            a.value(k)?;
        }
        let strategy = match a.text("strategy")? {
            "none" => Strategy::None,
            "percentile" => Strategy::Percentile {
                q: a.number("percentile")?,
                eps,
                out_range,
                clamp: a.flag("clamp")?,
                min_scale: a.number("min_scale")?,
            },
            "zscore" => Strategy::Zscore { eps },
            "minmax" => Strategy::Minmax { out_range, eps },
            other => {
                return Err(value_error(format!(
                    "Unknown normalization strategy: {other}"
                )));
            }
        };
        Ok(ImageNormalization {
            strategy,
            source: a.text("source")?.to_owned(),
            zero_std: rule_of(a, "zero_std", "_zero_std", &ZeroStd::NAMES)?,
            magnitude: rule_of(a, "magnitude", "_magnitude", &Magnitude::NAMES)?,
        })
    }
}

impl StageSpec for KSpaceNormalization {
    const SPEC: Spec = Spec {
        name: "KSpaceNormalizationTransform",
        options: &[
            Opt::required("percentile", Ty::Number),
            Opt::required("eps", Ty::Number),
            Opt::required("log_scaling", Ty::Bool),
            Opt::required("center_fraction", Ty::Maybe(&Ty::Number)),
            Opt::required("scale_domain", Ty::Text),
            Opt::required("phase_encode_axis", Ty::Maybe(&Ty::Int)),
            Opt::required("scale_reference", Ty::Text),
            Opt::required("patch_dims", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let pe = match a.value("phase_encode_axis")? {
            Meta::Int(i) => Some(*i),
            _ => None,
        };
        let domain = Domain::parse(a.text("scale_domain")?, pe).map_err(value_error)?;
        let center_fraction = match a.value("center_fraction")? {
            Meta::None => None,
            _ => Some(a.number("center_fraction")?),
        };
        Ok(KSpaceNormalization {
            scale: ScaleSpec {
                percentile: a.number("percentile")?,
                eps: a.number("eps")?,
                log_scaling: a.flag("log_scaling")?,
                center_fraction,
                domain,
                patch: rule_of(a, "patch_dims", "_patch_dims", &PatchDims::NAMES)?,
            },
            input_reference: a.text("scale_reference")? == "input",
        })
    }
}

#[cfg(test)]
#[path = "norm_spec_tests.rs"]
mod tests;
