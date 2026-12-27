//! What the compile and precision gates read: every lane's kernel modules and precision rows.

use super::*;

/// The lanes' own kernel modules.
pub(in crate::backend::cuda) fn modules() -> impl Iterator<Item = &'static Module> {
    [
        gram::MODULES,
        kspace::MODULES,
        splitting::MODULES,
        lowrank::MODULES,
        noncart::MODULES,
        nonlinear::MODULES,
        signal::MODULES,
        field::MODULES,
        field_regions::MODULES,
        fit::MODULES,
        fit_lcm::MODULES,
        dynamic::MODULES,
        fit_spectral::MODULES,
        qmri::MODULES,
        qmri_maps::MODULES,
        qmri_bssfp::MODULES,
        krylov::MODULES,
        qmri_smooth::MODULES,
        sparsity::MODULES,
        contrast::MODULES,
        stencil::MODULES,
    ]
    .into_iter()
    .flatten()
    .copied()
}

/// The lanes' own precision rows.
pub(in crate::backend::cuda) fn precision() -> impl Iterator<Item = Row> {
    [
        gram::PRECISION,
        kspace::PRECISION,
        splitting::PRECISION,
        lowrank::PRECISION,
        noncart::PRECISION,
        nonlinear::PRECISION,
        signal::PRECISION,
        field::PRECISION,
        field_regions::PRECISION,
        fit::PRECISION,
        fit_lcm::PRECISION,
        dynamic::PRECISION,
        denoised::PRECISION,
        qmri::PRECISION,
        qmri_maps::PRECISION,
        qmri_bssfp::PRECISION,
        krylov::PRECISION,
        qmri_smooth::PRECISION,
        sparsity::PRECISION,
        contrast::PRECISION,
        stencil::PRECISION,
    ]
    .into_iter()
    .flatten()
    .copied()
}
