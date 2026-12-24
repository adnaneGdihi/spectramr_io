//! Six project stages built from the attributes their shells give as options
//! (`_plane_options`): `NoiseGateTransform`, `AcquiredMeasurement`, `KSpaceTruncation`,
//! `PhysicsSynchronization`, `ScoutAcquisitionTransform` and `SVDCoilCompressionOnInput`.
//! Equivalence: bitwise; only where the options come from changes. Sizes from the caller are
//! checked (`usize::try_from`) and refused by option name.
//! Peak memory: the options.

use super::super::super::coils::compress::Solver;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::layout::PeAxis;
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::acquired::AcquiredMeasurement;
use super::compress::SvdCompression;
use super::noise_gate::NoiseGate;
use super::norm_spec::value_error;
use super::scout::ScoutAcquisition;
use super::sync::PhysicsSynchronization;
use super::truncation::KSpaceTruncation;

/// Option `k` as a size; a negative int is refused by name.
pub(super) fn size(a: &Args<'_>, k: &'static str) -> Result<usize, Refusal> {
    usize::try_from(a.int(k)?).map_err(|_| a.wrong_value(k))
}

/// Option `k` as two sizes.
pub(super) fn size_pair(a: &Args<'_>, k: &'static str) -> Result<(usize, usize), Refusal> {
    match a.ints(k)?.as_slice() {
        &[x, y] => match (usize::try_from(x), usize::try_from(y)) {
            (Ok(x), Ok(y)) => Ok((x, y)),
            _ => Err(a.wrong_value(k)),
        },
        _ => Err(a.wrong_value(k)),
    }
}

pub(super) fn owned(v: Vec<&str>) -> Vec<String> {
    v.into_iter().map(str::to_owned).collect()
}

impl StageSpec for NoiseGate {
    const SPEC: Spec = Spec {
        name: "NoiseGateTransform",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("threshold_percentile", Ty::Number),
            Opt::required("mask_value", Ty::Number),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(NoiseGate {
            keys: owned(a.texts("keys")?),
            percentile: a.number("threshold_percentile")?,
            mask_value: a.number("mask_value")?,
        })
    }
}

impl StageSpec for AcquiredMeasurement {
    const SPEC: Spec = Spec {
        name: "AcquiredMeasurement",
        options: &[Opt::required("phase_encode_axis", Ty::Int)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let pe = PeAxis::from_int(a.int("phase_encode_axis")?).map_err(value_error)?;
        Ok(AcquiredMeasurement {
            pe_last: pe == PeAxis::H,
        })
    }
}

impl StageSpec for KSpaceTruncation {
    const SPEC: Spec = Spec {
        name: "KSpaceTruncation",
        options: &[
            Opt::required("size", Ty::Ints),
            Opt::required("kspace_dataset", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(KSpaceTruncation {
            size: size_pair(a, "size")?,
            kspace_dataset: a.flag("kspace_dataset")?,
        })
    }
}

impl StageSpec for PhysicsSynchronization {
    const SPEC: Spec = Spec {
        name: "PhysicsSynchronization",
        options: &[
            Opt::required("source_key", Ty::Text),
            Opt::required("kspace_key", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(PhysicsSynchronization {
            source_key: a.text("source_key")?.to_owned(),
            kspace_key: a.text("kspace_key")?.to_owned(),
        })
    }
}

impl StageSpec for ScoutAcquisition {
    const SPEC: Spec = Spec {
        name: "ScoutAcquisitionTransform",
        options: &[
            Opt::required("scout_resolution", Ty::Ints),
            Opt::required("domain", Ty::Text),
            Opt::required("keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(ScoutAcquisition {
            resolution: size_pair(a, "scout_resolution")?,
            image_domain: a.text("domain")? == "image",
            keys: owned(a.texts("keys")?),
        })
    }
}

impl StageSpec for SvdCompression {
    const SPEC: Spec = Spec {
        name: "SVDCoilCompressionOnInput",
        options: &[
            Opt::required("num_virtual_coils", Ty::Int),
            Opt::required("calibration_lines", Ty::Maybe(&Ty::Int)),
            Opt::required("basis_solver", Ty::Text),
            Opt::required("non_coil", Ty::Texts),
            Opt::optional("observed", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let lines = match a.value("calibration_lines")? {
            Meta::None => None,
            _ => Some(size(a, "calibration_lines")?),
        };
        Ok(SvdCompression {
            k: size(a, "num_virtual_coils")?,
            lines,
            solver: Solver::parse(a.text("basis_solver")?).map_err(value_error)?,
            non_coil: owned(a.texts("non_coil")?),
            observed: matches!(a.optional("observed")?, Some(Meta::Bool(true))),
        })
    }
}

#[cfg(test)]
#[path = "shell_spec_tests.rs"]
mod tests;
