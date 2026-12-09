//! `EspiritSensitivity` and `MrfSpiral` built from their shells' scalar options and the core
//! handle the shell built them from (`Ty::Core`, a resource).
//! Peak memory: the key list.

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::espirit_stage::{EspiritSensitivity, MapCache};
use super::mrf_spiral::{MrfSpiral, SpiralWindows};

fn count(a: &Args<'_>, k: &'static str) -> Result<usize, Refusal> {
    usize::try_from(a.int(k)?).map_err(|_| a.wrong_value(k))
}

impl StageSpec for EspiritSensitivity {
    const SPEC: Spec = Spec {
        name: "ESPIRiTSensitivityTransform",
        options: &[
            Opt::required("acs_size", Ty::Int),
            Opt::required("kernel_size", Ty::Int),
            Opt::required("eigen_threshold", Ty::Number),
            Opt::required("keys", Ty::Texts),
            Opt::required("strict", Ty::Bool),
            Opt::optional("cache", Ty::Core),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        Ok(EspiritSensitivity {
            acs_size: count(a, "acs_size")?,
            kernel_size: count(a, "kernel_size")?,
            eigen_threshold: a.number("eigen_threshold")?,
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            strict: a.flag("strict")?,
            cache: a.core::<MapCache>("cache")?,
        })
    }
}

impl StageSpec for MrfSpiral {
    const SPEC: Spec = Spec {
        name: "MRFSpiralTrajectorySimulation",
        options: &[Opt::required("windows", Ty::Core)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let windows = a.core::<SpiralWindows>("windows")?;
        windows
            .map(|windows| MrfSpiral { windows })
            .ok_or_else(|| a.wrong_value("windows"))
    }
}

#[cfg(test)]
#[path = "core_spec_tests.rs"]
mod tests;
