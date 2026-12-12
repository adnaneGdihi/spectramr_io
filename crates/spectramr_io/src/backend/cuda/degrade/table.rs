//! The device stage's op tables: which `(source, axis)` has a device body, of which kind, and
//! the workspace its `extra` region needs; a host-known op without one is refused by name.

use super::WsCtx;
use super::{
    Dev, Outcome, core_lv, cs, fold, kart, kline, knoise, kplan, kpose, krf, noise, offres, ops,
    phys, rigid, sense, twin,
};
use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::{Call, Ctx, Source};

/// An op's device body on complex `(x, out)`.
pub(super) type Run = fn(&Dev, &Ctx, &[(String, Meta)], (u64, u64)) -> Result<Outcome>;
/// A core op's device body on `(x, out)` in the input's own dtype (`real`: float32).
pub(super) type Native = fn(&Dev, &Ctx, &[(String, Meta)], bool, (u64, u64)) -> Result<()>;

/// The twin's chain: the call's axis and chain stages.
pub(super) type Chain = fn(&Dev, &Ctx, &[&str], &[(String, Meta)], (u64, u64)) -> Result<Outcome>;

#[derive(Clone, Copy)]
pub(super) enum Body {
    Complex(Run),
    Native(Native),
    Phys(phys::Run),
    Twin(Chain),
}
/// The workspace bytes an op needs past the shared [`Layout`] (its `extra` region).
pub(super) type Extra = fn(&Call, &[(String, Meta)], &Launch, &WsCtx) -> Result<usize>;

pub(super) fn no_extra(_: &Call, _: &[(String, Meta)], _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(0)
}

/// The registry ops the device stage runs.
const OPS: [(&str, Run, Extra); 39] = [
    ("rigid_motion", rigid::rigid, rigid::rigid_extra),
    ("correlated_coil_noise", ops::corr, no_extra),
    ("gibbs", ops::gibbs, no_extra),
    ("recon_apodization", ops::apodization, no_extra),
    ("zero_fill_interp", ops::zero_fill, no_extra),
    ("t2star_blur", ops::t2star, no_extra),
    ("slice_pve", ops::slice_pve, no_extra),
    ("offres_blur_noncartesian", offres::run, offres::extra),
    ("cs_recon_artifacts", cs::run, cs::extra),
    ("cartesian_undersamp", kplan::cartesian, no_extra),
    ("vd_undersamp", kplan::vd_undersamp, no_extra),
    ("vd_cartesian", kplan::vd_cartesian, no_extra),
    ("partial_fourier", kplan::partial_fourier, no_extra),
    ("nyquist_ghost", kplan::nyquist_ghost, no_extra),
    ("stimulated_echo", kplan::stimulated_echo, no_extra),
    ("random_motion", kplan::random_motion, no_extra),
    ("translation_drift", kplan::translation_drift, no_extra),
    ("sudden_motion", kplan::sudden_motion, no_extra),
    ("mechanical_vibration", kplan::vibration, no_extra),
    ("receiver_gain_drift", kplan::gain_drift, no_extra),
    ("tse_t2_blur", kplan::tse_t2_blur, no_extra),
    ("t1_shot_blur", kplan::t1_shot_blur, no_extra),
    ("complex_gaussian", noise::complex_gaussian, no_extra),
    ("adc_clipping", kart::clipping, no_extra),
    ("adc_quantization", kart::quantization, no_extra),
    ("spike", krf::spike, krf::spike_extra),
    ("emi", krf::emi, krf::emi_extra),
    ("iq_ghost", kart::iq_ghost, no_extra),
    ("coil_dropout", kart::dropout, no_extra),
    ("antialias_rolloff", knoise::antialias, no_extra),
    ("resolution_snr", knoise::resolution, no_extra),
    ("pulsatile_motion", kpose::pulsatile, kpose::extra),
    ("respiratory_motion", kpose::respiratory, kpose::extra),
    (
        "local_intermittent_motion",
        kpose::local_intermittent,
        kpose::extra,
    ),
    ("radial_undersamp", kplan::radial, no_extra),
    ("emi_burst", kline::emi_burst, no_extra),
    ("gradient_delay", kline::gradient_delay, kline::gdelay_extra),
    ("gfactor_noise", sense::gfactor, sense::gf_extra),
    ("pi_residual_aliasing", sense::pi_residual, sense::pi_extra),
];

/// The core-library ops the device stage runs.
const CORE_OPS: [(&str, Run, Extra); 2] = [
    ("kspace_undersample", kplan::kspace_undersample, no_extra),
    ("motion", kplan::core_motion, no_extra),
];

/// The core-library ops that run in the input's dtype (`domain::run_core`).
const CORE_NATIVE: [(&str, Native, Extra); 6] = [
    ("gaussian_noise", noise::gaussian_noise, noise::core_extra),
    ("rician_noise", noise::rician_noise, noise::core_extra),
    ("gamma", core_lv::gamma, no_extra),
    ("contrast", core_lv::contrast, core_lv::contrast_extra),
    ("bias_field", core_lv::bias_field, core_lv::bias_field_extra),
    (
        "gaussian_blur",
        core_lv::gaussian_blur,
        core_lv::gaussian_blur_extra,
    ),
];

/// The registry ops that run in the input's dtype (`domain::run_core`).
const REG_NATIVE: [(&str, Native, Extra); 1] = [("fov_foldover", fold::run, fold::extra)];

fn native(source: Source) -> &'static [(&'static str, Native, Extra)] {
    match source {
        Source::Core => &CORE_NATIVE,
        Source::Registry => &REG_NATIVE,
        _ => &[],
    }
}

/// The physics-field ops, run in the input's own domain (`phys`).
fn phys_ops(source: Source) -> &'static [(&'static str, phys::Run, Extra)] {
    match source {
        Source::Registry => phys::OPS,
        _ => &[],
    }
}

/// The physics-field ops on the lifted complex batch (`phys::LIFTED`: k-space plans).
fn lifted(source: Source) -> &'static [(&'static str, Run, Extra)] {
    match source {
        Source::Registry => phys::LIFTED,
        _ => &[],
    }
}

fn table(source: Source) -> &'static [(&'static str, Run, Extra)] {
    match source {
        Source::Registry => &OPS,
        Source::Core => &CORE_OPS,
        Source::Twin => &[],
    }
}

/// The `(source, axis)` names the device stage runs.
pub fn names() -> Vec<(&'static str, &'static str)> {
    [Source::Registry, Source::Core, Source::Twin]
        .into_iter()
        .flat_map(|s| {
            let a = table(s)
                .iter()
                .chain(lifted(s))
                .map(move |(n, _, _)| (s.label(), *n));
            let b = native(s).iter().map(move |(n, _, _)| (s.label(), *n));
            let p = phys_ops(s).iter().map(move |(n, _, _)| (s.label(), *n));
            a.chain(b).chain(p)
        })
        .chain(twin::names().map(|n| (Source::Twin.label(), n)))
        .collect()
}

pub(super) fn lookup(source: Source, name: &str) -> Result<(Body, Extra)> {
    crate::degrade::check_name(source, name)?;
    if source == Source::Twin && twin::names().any(|n| n == name) {
        return Ok((Body::Twin(twin::chain), twin::extra));
    }
    if let Some((_, f, e)) = lifted(source).iter().find(|(n, _, _)| *n == name) {
        return Ok((Body::Complex(*f), *e));
    }
    if let Some((_, f, e)) = phys_ops(source).iter().find(|(n, _, _)| *n == name) {
        return Ok((Body::Phys(*f), *e));
    }
    resolve(source, name, table(source), native(source))
}

/// The device body of a host-known `name` in these tables, or the refusal of one without.
fn resolve(
    source: Source,
    name: &str,
    complex: &[(&str, Run, Extra)],
    core: &[(&str, Native, Extra)],
) -> Result<(Body, Extra)> {
    let complex = complex.iter().find(|(n, _, _)| *n == name);
    let core = core.iter().find(|(n, _, _)| *n == name);
    match (complex, core) {
        (Some((_, f, e)), _) => Ok((Body::Complex(*f), *e)),
        (None, Some((_, f, e))) => Ok((Body::Native(*f), *e)),
        (None, None) => Err(Error::Unsupported(format!(
            "{}/{name} has no CUDA stage yet; the device stage runs {:?} \
             (degrade_into runs every op on the host)",
            source.label(),
            names()
        ))),
    }
}

/// A SENSE solve the host raises on (`kernels::linalg::inv`); the pivot value stays on the device.
const SINGULAR: &[(i32, &str)] = &[(1, "inverse: the matrix is singular")];

/// The ops that write per-item status codes, with their reasons.
const STATUS: &[(&str, &[(i32, &str)])] = &[
    ("gfactor_noise", SINGULAR),
    ("pi_residual_aliasing", SINGULAR),
];

/// The status codes `(source, axis)` writes and their reasons; empty when it reports none.
pub fn reasons(source: Source, name: &str) -> &'static [(i32, &'static str)] {
    match source {
        Source::Registry => STATUS
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(&[], |(_, r)| *r),
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A host op absent from the device tables is refused by name, never run on the host; the
    // tables are passed in, so the check does not depend on which real ops still lack a body.
    #[test]
    fn a_host_op_without_a_device_body_is_refused() {
        crate::degrade::check_name(Source::Registry, "gibbs").unwrap();
        let err = resolve(Source::Registry, "gibbs", &[], &[]).err().unwrap();
        assert!(matches!(&err, Error::Unsupported(m) if m.contains("gibbs has no CUDA stage")));
    }
}
