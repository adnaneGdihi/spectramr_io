//! Project stages with no draws built from their shells' `_plane_options()`: `GraphEncoding`, the
//! two homomorphic bias-field stages, `PhaseResidual`, `SliceProfile`, `SmartGeometric` and
//! `MetaTaskUndersample`. A row with a constructor check lists only the check's options in
//! `plane_table()`; the rest are the shell's attributes, not user knobs. `SliceProfile`'s
//! `thickness_text` is `str(slice_thickness_mm)`, derived here rather than given.
//! Equivalence: bitwise; only where the options come from changes. Peak memory: the key lists.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::checks::{owned, text};
use super::graph_encoding::GraphEncoding;
use super::homomorphic::{Correction, Decomposition};
use super::meta_task::MetaTaskUndersample;
use super::phase_residual::PhaseResidual;
use super::slice_profile::{Profile, SliceProfile};
use super::smart_geometric::SmartGeometric;

/// A non-negative int option as a size; anything else is refused by the option's name.
fn size(a: &Args<'_>, k: &'static str) -> Result<usize, Refusal> {
    usize::try_from(a.int(k)?).map_err(|_| a.wrong_value(k))
}

fn texts(a: &Args<'_>, k: &'static str) -> Result<Vec<String>, Refusal> {
    Ok(a.texts(k)?.into_iter().map(str::to_owned).collect())
}

fn key(a: &Args<'_>, k: &'static str) -> Result<String, Refusal> {
    Ok(a.text(k)?.to_owned())
}

impl StageSpec for GraphEncoding {
    const SPEC: Spec = Spec {
        name: "GraphEncodingTransform",
        options: &[
            Opt::required("k_neighbors", Ty::Int),
            Opt::required("max_nodes", Ty::Int),
            Opt::required("normalize_coords", Ty::Bool),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let run_seed = match a.value("run_seed")? {
            Meta::None => None,
            _ => Some(a.int("run_seed")?),
        };
        Ok(GraphEncoding {
            k_neighbors: a.int("k_neighbors")?,
            max_nodes: a.int("max_nodes")?,
            normalize_coords: a.flag("normalize_coords")?,
            run_seed,
        })
    }
}

impl StageSpec for Decomposition {
    const SPEC: Spec = Spec {
        name: "HomomorphicBiasFieldDecomposition",
        options: &[
            Opt::required("epsilon", Ty::Number),
            Opt::required("smoothness", Ty::Number),
            Opt::required("kernel_size", Ty::Int),
            Opt::required("image_key", Ty::Text),
            Opt::required("store_bias_key", Ty::Text),
            Opt::required("store_anatomy_key", Ty::Text),
            Opt::required("enabled", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(Decomposition {
            epsilon: a.number("epsilon")?,
            smoothness: a.number("smoothness")?,
            kernel_size: size(a, "kernel_size")?,
            image_key: key(a, "image_key")?,
            bias_key: key(a, "store_bias_key")?,
            anatomy_key: key(a, "store_anatomy_key")?,
            enabled: a.flag("enabled")?,
        })
    }
}

impl StageSpec for Correction {
    const SPEC: Spec = Spec {
        name: "HomomorphicBiasFieldCorrection",
        options: &[
            Opt::required("smoothness", Ty::Number),
            Opt::required("kernel_size", Ty::Int),
            Opt::required("foreground_fraction", Ty::Number),
            Opt::required("image_key", Ty::Text),
            Opt::required("store_bias_key", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(Correction {
            smoothness: a.number("smoothness")?,
            kernel_size: size(a, "kernel_size")?,
            foreground_fraction: a.number("foreground_fraction")?,
            image_key: key(a, "image_key")?,
            store_bias_key: key(a, "store_bias_key")?,
        })
    }
}

impl StageSpec for PhaseResidual {
    const SPEC: Spec = Spec {
        name: "PhaseResidualTransform",
        options: &[
            Opt::required("kernel_size", Ty::Int),
            Opt::required("keys", Ty::Texts),
            Opt::required("output_key", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(PhaseResidual {
            kernel_size: size(a, "kernel_size")?,
            keys: texts(a, "keys")?,
            output_key: key(a, "output_key")?,
        })
    }
}

impl StageSpec for SliceProfile {
    const SPEC: Spec = Spec {
        name: "SliceProfileTransform",
        options: &[
            Opt::required("profile", Ty::Text),
            Opt::required("slice_thickness_mm", Ty::Number),
            Opt::required("kernel_length", Ty::Int),
            Opt::required("decimate", Ty::Bool),
            Opt::required("z_axis", Ty::Int),
            Opt::required("keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let name = a.text("profile")?;
        let profile = Profile::parse(name)
            .ok_or_else(|| Refusal::owner(Class::Value, Profile::unknown(name)))?;
        Ok(SliceProfile {
            profile,
            thickness_mm: a.number("slice_thickness_mm")?,
            thickness_text: text(a.value("slice_thickness_mm")?),
            kernel_length: size(a, "kernel_length")?,
            decimate: a.flag("decimate")?,
            z_axis: a.int("z_axis")?,
            keys: texts(a, "keys")?,
        })
    }
}

impl StageSpec for SmartGeometric {
    const SPEC: Spec = Spec {
        name: "SmartGeometricStandardization",
        options: &[Opt::required("target_shape", Ty::Ints)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let t = a
            .ints("target_shape")?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| a.wrong_value("target_shape"))?;
        let target = <[usize; 2]>::try_from(t.as_slice()).map_err(|_| {
            Refusal::owner(
                Class::Value,
                format!(
                    "SmartGeometricStandardization target_shape[:2] must hold (H, W); got {t:?}"
                ),
            )
        })?;
        Ok(SmartGeometric { target })
    }
}

impl StageSpec for MetaTaskUndersample {
    const SPEC: Spec = Spec {
        name: "MetaTaskUndersample",
        options: &[Opt::required("acceleration", Ty::Maybe(&Ty::Number))],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let acceleration = match a.value("acceleration")? {
            Meta::None => None,
            _ => Some(a.number("acceleration")?),
        };
        MetaTaskUndersample::new(acceleration).map_err(owned)
    }
}

#[cfg(test)]
#[path = "plain_spec_tests.rs"]
mod tests;
