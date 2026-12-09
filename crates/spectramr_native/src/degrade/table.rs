//! The 92 `(source, axis)` names, each ported (kernel, options, draws), planned (none today) or
//! refused (the owner's reason), in the owners' order (`registry._ORDER`, `DEGRADATION_LIBRARY`,
//! `NATIVE_DEGRADATION_AXES`), which `test_degrade_table.py` checks against the live tables.

use super::super::core::error::{Error, Result};
use super::{Applied, C32, Ctx, Data, DataMut};
use super::{
    blur, burst, chemical, coils, cs, dipole, drift, fat_water, field_contrast, field_maps, fields,
    flow, fold, geometric, geowarp, gradwarp, interference, level, lines, magic, metal, motion,
    noise, offres, phase, receive, regional, respiratory, sar, sense, sense_pi, sequence, spokes,
    transmit, transmit_prep, undersample, warp, windows,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Registry,
    Core,
    Twin,
}

impl Source {
    pub fn parse(name: &str) -> Result<Source> {
        match name {
            "physics_registry" => Ok(Source::Registry),
            "core_library" => Ok(Source::Core),
            "twin_native" => Ok(Source::Twin),
            _ => Err(Error::Value(format!(
                "unknown source {name:?}; expected one of ['core_library', 'physics_registry', 'twin_native']"
            ))),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Source::Registry => "physics_registry",
            Source::Core => "core_library",
            Source::Twin => "twin_native",
        }
    }

    /// The seed scope: the axis itself for the registry, `<source>/<axis>` for the others.
    pub fn scope(self, name: &str) -> String {
        match self {
            Source::Registry => name.to_owned(),
            _ => format!("{}/{name}", self.label()),
        }
    }
}

pub type ComplexOp = fn(&Ctx, &mut [C32]) -> Result<Applied>;
pub type MagOp = fn(&Ctx, &mut [f32]) -> Result<Applied>;
pub type CoreOp = fn(&Ctx, DataMut) -> Result<()>;
pub type GatherOp = fn(&Ctx, &[C32], &mut [C32]) -> Result<Applied>;
pub type CoreGatherOp = fn(&Ctx, Data, DataMut) -> Result<Applied>;

#[derive(Clone, Copy)]
pub enum Kernel {
    /// On `_ensure_complex(x)` in place; a real input gets `|y|` back.
    Complex(ComplexOp),
    /// On the magnitude (`|x|`, or a real `x` as it is); a complex input gets its phase back.
    Magnitude(MagOp),
    /// On `x` in its own dtype.
    Core(CoreOp),
    /// As [`Kernel::Core`], reading `x` and writing `out` in one pass (`Identity`: `out = x`).
    CoreGather(CoreGatherOp),
    /// As [`Kernel::Complex`], reading `_ensure_complex(x)` and writing `out` (a resampling
    /// cannot run in place, so `x` is not first copied to `out`).
    Gather(GatherOp),
    /// A digital-twin stage chain ([`super::twin::chain`]), run as [`Kernel::Gather`].
    Twin,
    Bound(super::op::Bound),
}

#[derive(Clone, Copy)]
pub struct Op {
    pub kernel: Kernel,
    pub opts: &'static [&'static str],
    pub draws: &'static [&'static str],
    /// The named inputs it reads ([`super::inputs`]).
    pub inputs: &'static [&'static str],
    pub multicoil: bool,
    /// Reads [`super::Pool`]: a statistic over the call or per sample.
    pub pooled: bool,
}

#[derive(Clone, Copy)]
enum Entry {
    Ported(Op),
    /// Kept for the next port: no op is planned today.
    #[allow(dead_code)]
    Planned(&'static str),
    /// `(supported modes, detail)` of a registry op with no 2-D slice implementation.
    Refused(&'static str, &'static str),
}

const fn op(
    kernel: Kernel,
    opts: &'static [&'static str],
    draws: &'static [&'static str],
) -> Entry {
    Entry::Ported(Op {
        kernel,
        opts,
        draws,
        inputs: &[],
        multicoil: false,
        pooled: false,
    })
}

/// `e` reading the named inputs `inputs`.
const fn needs(e: Entry, inputs: &'static [&'static str]) -> Entry {
    match e {
        Entry::Ported(o) => Entry::Ported(Op { inputs, ..o }),
        other => other,
    }
}

/// `e` with its statistic pooled as the call states.
const fn pooled(e: Entry) -> Entry {
    match e {
        Entry::Ported(o) => Entry::Ported(Op { pooled: true, ..o }),
        other => other,
    }
}

const SENSE_INPUTS: &[&str] = &["voxel_mm", "coil_maps", "coil_covariance"];
const NO_DEPTH: &str =
    "a single slice has no entry depth, so there is no inflow gradient to simulate";
const MS_VOL: &str = "['multislice_2d', 'volume_3d']";

#[rustfmt::skip]
const REGISTRY: [(&str, Entry); 70] = [
    ("complex_gaussian", op(super::op::complex!(noise::ComplexGaussian), &["snr_max_db", "snr_min_db"], &["re", "im"])),
    ("rician", op(super::op::mag!(noise::Rician), &["sigma_max"], &["eta1", "eta2"])),
    ("emi", op(Kernel::Complex(interference::emi), &["n_tones", "max_amp_ratio"], &["pos", "amp", "rows"])),
    ("cartesian_undersamp", op(super::op::complex!(undersample::Cartesian), &["R_max", "center_fraction"], &["perm"])),
    ("vd_undersamp", op(super::op::complex!(undersample::Vd2d), &["R_max", "alpha"], &["rand"])),
    ("vd_cartesian", op(super::op::complex!(undersample::VdCartesian), &["R_max", "alpha", "center_fraction"], &["lines"])), ("radial_undersamp", op(super::op::complex!(spokes::Radial), &["R_max"], &["rand"])), ("rigid_motion", op(Kernel::Complex(warp::rigid), &["max_translation", "max_translation_px", "max_rotation"], &["rand"])),
    ("pulsatile_motion", op(Kernel::Complex(warp::pulsatile), &["max_amplitude_px", "base_freq_hz", "tr_s", "n_phase_bins"], &["rand"])), ("translation_drift", op(super::op::complex!(motion::TranslationDrift), &["max_drift_px"], &[])), ("sudden_motion", op(super::op::complex!(motion::Sudden), &["max_shift_px"], &[])),
    ("random_motion", op(super::op::complex!(motion::Random), &["max_shift_px"], &["rand"])),
    ("nyquist_ghost", op(super::op::complex!(lines::NyquistGhost), &["max_phase_rad"], &[])),
    ("gibbs", op(Kernel::Complex(windows::gibbs), &["min_truncation_radius", "truncation_fraction"], &[])), ("b0", op(Kernel::Complex(field_maps::b0), &["strength", "max_strength"], &["randn"])),
    ("b0_geometric_distortion", op(Kernel::Gather(geometric::b0_geometric), &["max_b0_strength", "b0_strength", "dwell_time", "sequence"], &["randn"])),
    ("bias", op(super::op::complex!(level::Bias), &["max_log_b"], &["rand"])),
    ("t2star_blur", op(super::op::complex!(windows::T2star), &["max_readout_over_t2", "echo"], &[])), ("slice_pve", op(super::op::complex!(windows::SlicePve), &["max_kernel_px"], &[])), ("eddy", op(Kernel::Complex(phase::eddy), &["linear_phase_scale", "strength"], &["randn"])),
    ("spike", op(Kernel::Complex(interference::spike_noise), &["max_probability", "probability"], &["rand"])),
    ("chemical_shift", needs(op(Kernel::Complex(chemical::chemical_shift), &["max_shift_pixels", "shift_pixels", "b0_T", "bw_per_pixel_hz", "sigma_cs_ppm", "fat_fraction"], &[]), &["fat_fraction_map"])), ("susceptibility", op(super::op::complex!(dipole::Susceptibility), &["max_dropout_pct", "b0_axis", "slice_plane"], &["randn"])), ("coil_miscal", op(super::op::complex!(fields::CoilMiscal), &["max_relative_error"], &["rand"])),
    ("geometric_warp", op(Kernel::Gather(geowarp::geometric_warp), &["max_amplitude_px", "n_modes"], &["rand"])), ("gradient_nonlinearity", op(Kernel::Gather(geowarp::gradient_nonlinearity), &["severity", "max_severity"], &["randn"])), ("magic_angle", needs(op(Kernel::Complex(magic::magic_angle), &["te", "t2_base", "t2_magic", "collagen_fraction", "tissue_class"], &["rand"]), &["foreground_mask"])),
    ("concomitant_phase", op(super::op::complex!(phase::Concomitant), &["b0_T", "max_gradient_mT_per_m", "voxel_size_mm", "duration_ms"], &[])),
    ("partial_fourier", op(super::op::complex!(lines::PartialFourier), &["min_fraction"], &[])),
    ("iq_ghost", op(super::op::complex!(phase::IqGhost), &["max_dc_offset", "max_iq_imbalance"], &["rand"])),
    ("stimulated_echo", op(super::op::complex!(phase::StimulatedEcho), &["max_amp", "max_shift_px"], &["rand"])), ("resolution_snr", op(super::op::complex!(windows::ResolutionSnr), &["fwhm_max_px", "snr_floor_db"], &["re", "im"])), ("respiratory_motion", needs(op(Kernel::Complex(respiratory::respiratory), &["si_axis", "ap_axis", "peak_si_mm", "peak_ap_scale", "trace", "reference", "period_s", "tr_s", "n_states"], &["t0"]), &["voxel_mm"])),
    ("local_intermittent_motion", needs(op(super::op::complex!(regional::LocalIntermittent), &["peak_mm", "max_block_fraction", "tr_s"], &["block", "rand"]), &["voxel_mm"])), ("metal_artifact", needs(op(Kernel::Core(metal::metal_artifact), &["max_radius_mm", "delta_chi_ppm", "b0_T", "readout_bw_hz_per_px", "te_ms", "gradient_echo", "rf_bandwidth_hz"], &["rand", "z0"]), &["voxel_mm"])),
    ("chemical_shift_phase", needs(op(Kernel::Magnitude(fat_water::chemical_shift_phase), &["b0_T", "fat_fraction", "sigma_ppm", "max_te_sweep"], &["rand"]), &["fat_map"])), ("flow_ghosts", needs(op(Kernel::Complex(flow::flow_ghosts), &["tr_ms", "t_card_ms", "max_depth"], &["rand"]), &["vessel_map"])), ("flow_voids", needs(op(Kernel::CoreGather(flow::flow_voids), &["te_ms", "max_velocity_cm_s"], &["rand"]), &["vessel_map", "voxel_mm"])),
    ("inflow_enhancement", Entry::Refused(MS_VOL, NO_DEPTH)),
    ("b0_drift", needs(op(super::op::complex!(drift::B0Drift), &["max_offset_hz", "bw_hz_per_px", "sequence", "esp_s"], &[]), &["voxel_mm"])), ("gradient_delay", needs(op(super::op::complex!(phase::GradientDelay), &["max_delay_dwell"], &[]), &["voxel_mm"])), ("gradient_scaling_drift", needs(op(super::op::complex!(gradwarp::GradientScalingDrift), &["max_scale", "static_fraction", "n_states"], &["rand"]), &["voxel_mm"])),
    ("mechanical_vibration", needs(op(super::op::complex!(motion::Vibration), &["max_amplitude_mm", "frequency_hz", "tr_s"], &["rand"]), &["voxel_mm"])), ("correlated_coil_noise", needs(op(super::op::complex!(coils::CorrelatedCoilNoise), &["n_coils", "sigma_max"], &["re", "im"]), &["coil_covariance"])), ("emi_burst", op(super::op::complex!(burst::EmiBurst), &["sigma_max", "frac_max"], &["re", "im", "start"])),
    ("receiver_gain_drift", op(super::op::complex!(receive::GainDrift), &["drift_max", "step_max_db"], &["rand"])),
    ("adc_clipping", op(super::op::complex!(receive::Clipping), &["depth", "min_clip_level"], &[])),
    ("adc_quantization", op(super::op::complex!(receive::Quantization), &["min_enob"], &[])),
    ("antialias_rolloff", op(super::op::complex!(windows::Antialias), &["noise_sigma", "max_inverse_cutoff"], &["re", "im"])),
    ("coil_dropout", Entry::Ported(Op { kernel: super::op::complex!(coils::CoilDropout), opts: &["mode", "n_coils", "max_fraction"], draws: &["rand"], inputs: &[], multicoil: true, pooled: false })),
    ("b1_transmit", needs(op(Kernel::Core(transmit::b1_transmit), &["sequence", "fa_deg", "tr_ms", "t1_ms", "kappa_peak"], &["rand"]), &["voxel_mm", "kappa_map"])),
    ("dielectric_b1", needs(op(Kernel::Core(transmit::dielectric_b1), &["b0_T", "eps_r", "sequence", "fa_deg", "tr_ms", "t1_ms", "standing_wave_amplitude"], &[]), &["voxel_mm"])), ("imperfect_fat_sat", needs(op(Kernel::Core(transmit_prep::imperfect_fat_sat), &["fat_fraction", "band_hz", "max_db0_hz"], &["rand", "fat"]), &["voxel_mm", "fat_map", "b0_map_hz"])), ("imperfect_inversion", needs(op(Kernel::Core(transmit_prep::imperfect_inversion), &["ti_ms", "max_inefficiency"], &[]), &["voxel_mm", "qmaps.t1", "qmaps.t2", "qmaps.pd"])),
    ("sar_limited_flip", needs(op(Kernel::Complex(sar::sar_limited_flip), &["etl", "esp_ms", "te_ms", "t1_ms", "t2_ms", "max_reduction_deg"], &[]), &["voxel_mm"])), ("fov_foldover", op(Kernel::Core(fold::fov_foldover), &["axes", "max_reduction"], &[])), ("tse_t2_blur", op(Kernel::Complex(sequence::tse_t2_blur), &["etl", "esp_ms", "order", "max_train_over_t2"], &[])),
    ("t1_shot_blur", op(Kernel::Complex(sequence::t1_shot_blur), &["t1_ms", "ti_ms", "fa_deg", "tr_ro_ms", "order", "profile_ti_fa_ignored", "max_train_over_t1"], &[])), ("offres_blur_noncartesian", op(Kernel::Complex(offres::offres_blur), &["t_ro_ms", "b0_map_hz", "trajectory", "readout_times_s", "n_spokes", "samples_per_spoke", "max_cycles"], &["rand"])),
    ("slice_crosstalk", Entry::Refused("['multislice_2d']", "a single 2-D slice has no neighbouring slice to saturate it (the digital twin's rf_crosstalk stage is the in-plane proxy)")),
    ("through_plane_pve", Entry::Refused(MS_VOL, "it needs the slice axis D to average across; slice_pve is the 2-D readout-blur proxy")),
    ("spin_history", Entry::Refused(MS_VOL, "spin history moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("off_resonance_slice_shift", Entry::Refused(MS_VOL, "the slice-select shift moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("gfactor_noise", needs(op(Kernel::Complex(sense::gfactor_noise), &["acceleration", "n_coils", "caipi_shift", "sigma_max"], &["csm", "re", "im"]), SENSE_INPUTS)),
    ("pi_residual_aliasing", Entry::Ported(Op { kernel: Kernel::Complex(sense_pi::pi_residual_aliasing), opts: &["acceleration", "caipi_shift", "eps_max"], draws: &["csm", "eps"], inputs: SENSE_INPUTS, multicoil: true, pooled: false })),
    ("cs_recon_artifacts", op(super::op::complex!(cs::CsRecon), &["r_max", "lambda_max", "lambda_ramp", "iterations", "wavelet_levels", "center_fraction", "alpha"], &["lines"])),
    ("recon_apodization", op(super::op::complex!(windows::Apodization), &["window", "max_strength"], &[])), ("zero_fill_interp", op(super::op::complex!(windows::ZeroFill), &["max_fraction"], &[])), ("gradwarp_residual", needs(op(super::op::gather!(gradwarp::GradwarpResidual), &["eps_max"], &["randn"]), &["voxel_mm"])),
    ("field_contrast", needs(op(Kernel::Core(field_contrast::field_contrast), &["b0_T", "tr_ms", "te_ms", "ti_ms", "fa_deg", "sequence", "beta", "gamma_t2", "floor_field_T"], &[]), &["qmaps.t1", "qmaps.t2", "qmaps.pd"])),
];

#[rustfmt::skip]
const CORE: [(&str, Entry); 8] = [
    ("gaussian_noise", pooled(op(Kernel::Core(noise::core_gaussian), &[], &["re", "im"]))),
    ("rician_noise", pooled(op(Kernel::Core(noise::core_rician), &[], &["re", "im"]))),
    ("gaussian_blur", op(Kernel::Core(blur::core_gaussian_blur), &[], &[])),
    ("kspace_undersample", op(Kernel::Complex(undersample::core), &[], &["perm"])),
    ("motion", op(Kernel::Complex(motion::core), &[], &["perm", "rand"])),
    ("bias_field", op(Kernel::Core(level::core_bias_field), &[], &["rand"])),
    ("gamma", op(Kernel::Core(level::core_gamma), &[], &["rand"])),
    ("contrast", pooled(op(Kernel::Core(level::core_contrast), &[], &["rand"]))),
];

#[rustfmt::skip]
const TWIN: [&str; 14] = [
    "b0", "b0_distortion", "b1", "chemical_shift", "eddy_current", "gibbs",
    "gradient_nonlinearity", "magic_angle", "motion", "noise", "rf_crosstalk", "rf_zipper",
    "spike_noise", "undersampling",
];

fn entry(source: Source, name: &str) -> Option<Entry> {
    let find = |t: &[(&str, Entry)]| t.iter().find(|(n, _)| *n == name).map(|(_, e)| *e);
    match source {
        Source::Registry => find(&REGISTRY),
        Source::Core => find(&CORE),
        Source::Twin => TWIN.contains(&name).then_some(op(Kernel::Twin, &[], &[])),
    }
}

/// The source's names, in the owner's order.
pub fn names(source: Source) -> Vec<&'static str> {
    match source {
        Source::Registry => REGISTRY.iter().map(|(n, _)| *n).collect(),
        Source::Core => CORE.iter().map(|(n, _)| *n).collect(),
        Source::Twin => TWIN.to_vec(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ported,
    Planned(&'static str),
    Refused,
}

pub fn status(source: Source, name: &str) -> Option<Status> {
    entry(source, name).map(|e| match e {
        Entry::Ported(_) => Status::Ported,
        Entry::Planned(f) => Status::Planned(f),
        Entry::Refused(..) => Status::Refused,
    })
}

fn unknown(source: Source, name: &str) -> Error {
    let mut valid = names(source);
    valid.sort_unstable();
    match source {
        Source::Registry => Error::Key(format!("Unknown degradation '{name}'. Valid: {valid:?}")),
        _ => Error::Value(format!(
            "source {:?} has no operation {name:?}. Valid: {valid:?}",
            source.label()
        )),
    }
}

/// Why `name` of `source` is not served (its planned family or the owner's refusal), or None.
fn not_served(source: Source, name: &str, e: Entry) -> Option<Error> {
    match e {
        Entry::Ported(_) => None,
        Entry::Planned(fam) => Some(Error::Unsupported(format!(
            "{}/{name} is not ported to the native plane yet (planned, family {fam})",
            source.label()
        ))),
        Entry::Refused(modes, detail) => Some(Error::Value(format!(
            "axis {name:?} has no 2-D slice implementation (supported: {modes}); this transform \
             degrades each slice independently: {detail}"
        ))),
    }
}

pub(super) fn lookup(source: Source, name: &str) -> Result<Op> {
    let e = entry(source, name).ok_or_else(|| unknown(source, name))?;
    match (e, not_served(source, name, e)) {
        (Entry::Ported(op), _) => Ok(op),
        (_, Some(err)) => Err(err),
        (_, None) => Err(unknown(source, name)),
    }
}

/// One `(source, name)` of the table with its status, options (when ported) and reason.
pub struct Listed {
    pub source: Source,
    pub name: &'static str,
    pub status: Status,
    pub opts: &'static [&'static str],
    pub reason: Option<String>,
}

/// Every name of every source, in the owners' order.
pub fn listing() -> Vec<Listed> {
    let mut out = Vec::new();
    for source in [Source::Registry, Source::Core, Source::Twin] {
        for name in names(source) {
            let Some(e) = entry(source, name) else {
                continue;
            };
            let (status, opts) = match e {
                Entry::Ported(op) => (Status::Ported, op.opts),
                Entry::Planned(f) => (Status::Planned(f), &[][..]),
                Entry::Refused(..) => (Status::Refused, &[][..]),
            };
            let reason = not_served(source, name, e).map(|err| err.to_string());
            out.push(Listed {
                source,
                name,
                status,
                opts,
                reason,
            });
        }
    }
    out
}
