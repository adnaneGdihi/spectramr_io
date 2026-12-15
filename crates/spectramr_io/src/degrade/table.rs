//! The 92 `(source, axis)` names, each ported (kernel and draws; its options are its kernel's spec)
//! or refused (the owner's reason), in the owners' order (`registry._ORDER`, `DEGRADATION_LIBRARY`,
//! `NATIVE_DEGRADATION_AXES`), which `test_degrade_table.py` checks against the live tables.

use super::super::core::error::{Error, Result};
use super::op::{complex, core_gather, core_op, gather, mag, row};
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

#[derive(Clone, Copy)]
pub enum Kernel {
    /// A digital-twin stage chain ([`super::twin::chain`]), run as a gather.
    Twin,
    Bound(super::op::Bound),
}

#[derive(Clone, Copy)]
pub struct Op {
    pub kernel: Kernel,
    pub draws: &'static [&'static str],
    /// The named inputs it reads ([`super::inputs`]).
    pub inputs: &'static [&'static str],
    pub multicoil: bool,
    /// Reads [`super::Pool`]: a statistic over the call or per sample.
    pub pooled: bool,
}

impl Op {
    /// What a row leaves unsaid: no draws, no inputs, single-coil, nothing pooled.
    pub(super) const BASE: Op = Op {
        kernel: Kernel::Twin,
        draws: &[],
        inputs: &[],
        multicoil: false,
        pooled: false,
    };

    /// The options it takes: its kernel's spec, in the spec's order (the twin's are its own).
    pub fn names(&self) -> Vec<&'static str> {
        match self.kernel {
            Kernel::Bound(b) => b.spec().names(),
            Kernel::Twin => Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Row {
    Ported(Op),
    /// `(supported modes, detail)` of a registry op with no 2-D slice implementation.
    Refused(&'static str, &'static str),
}

const SENSE_INPUTS: &[&str] = &["voxel_mm", "coil_maps", "coil_covariance"];
const NO_DEPTH: &str =
    "a single slice has no entry depth, so there is no inflow gradient to simulate";
const MS_VOL: &str = "['multislice_2d', 'volume_3d']";

#[rustfmt::skip]
const REGISTRY: &[(&str, Row)] = &[
    ("complex_gaussian", row!(complex!(noise::ComplexGaussian), &["re", "im"])),
    ("rician", row!(mag!(noise::Rician), &["eta1", "eta2"])),
    ("emi", row!(complex!(interference::Emi), &["pos", "amp", "rows"])),
    ("cartesian_undersamp", row!(complex!(undersample::Cartesian), &["perm"])),
    ("vd_undersamp", row!(complex!(undersample::Vd2d), &["rand"])),
    ("vd_cartesian", row!(complex!(undersample::VdCartesian), &["lines"])), ("radial_undersamp", row!(complex!(spokes::Radial), &["rand"])), ("rigid_motion", row!(complex!(warp::RigidMotion), &["rand"])),
    ("pulsatile_motion", row!(complex!(warp::Pulsatile), &["rand"])), ("translation_drift", row!(complex!(motion::TranslationDrift), &[])), ("sudden_motion", row!(complex!(motion::Sudden), &[])),
    ("random_motion", row!(complex!(motion::Random), &["rand"])),
    ("nyquist_ghost", row!(complex!(lines::NyquistGhost), &[])),
    ("gibbs", row!(complex!(windows::Gibbs), &[])), ("b0", row!(complex!(field_maps::B0), &["randn"])),
    ("b0_geometric_distortion", row!(gather!(geometric::B0Geometric), &["randn"])),
    ("bias", row!(complex!(level::Bias), &["rand"])),
    ("t2star_blur", row!(complex!(windows::T2star), &[])), ("slice_pve", row!(complex!(windows::SlicePve), &[])), ("eddy", row!(complex!(phase::Eddy), &["randn"])),
    ("spike", row!(complex!(interference::SpikeNoise), &["rand"])),
    ("chemical_shift", row!(complex!(chemical::ChemicalShift), &[], inputs: &["fat_fraction_map"])), ("susceptibility", row!(complex!(dipole::Susceptibility), &["randn"])), ("coil_miscal", row!(gather!(fields::CoilMiscal), &["rand"])),
    ("geometric_warp", row!(gather!(geowarp::GeometricWarp), &["rand"])), ("gradient_nonlinearity", row!(gather!(geowarp::GradientNonlinearity), &["randn"])), ("magic_angle", row!(gather!(magic::MagicAngle), &["rand"], inputs: &["foreground_mask"])),
    ("concomitant_phase", row!(complex!(phase::Concomitant), &[])),
    ("partial_fourier", row!(complex!(lines::PartialFourier), &[])),
    ("iq_ghost", row!(complex!(phase::IqGhost), &["rand"])),
    ("stimulated_echo", row!(complex!(phase::StimulatedEcho), &["rand"])), ("resolution_snr", row!(complex!(windows::ResolutionSnr), &["re", "im"])), ("respiratory_motion", row!(complex!(respiratory::RespiratoryMotion), &["t0"], inputs: &["voxel_mm"])),
    ("local_intermittent_motion", row!(complex!(regional::LocalIntermittent), &["block", "rand"], inputs: &["voxel_mm"])), ("metal_artifact", row!(core_gather!(metal::MetalArtifact), &["rand", "z0"], inputs: &["voxel_mm"])),
    ("chemical_shift_phase", row!(core_gather!(fat_water::ChemicalShiftPhase), &["rand"], inputs: &["fat_map"])), ("flow_ghosts", row!(complex!(flow::FlowGhosts), &["rand"], inputs: &["vessel_map"])), ("flow_voids", row!(core_gather!(flow::FlowVoids), &["rand"], inputs: &["vessel_map", "voxel_mm"])),
    ("inflow_enhancement", Row::Refused(MS_VOL, NO_DEPTH)),
    ("b0_drift", row!(complex!(drift::B0Drift), &[], inputs: &["voxel_mm"])), ("gradient_delay", row!(complex!(phase::GradientDelay), &[], inputs: &["voxel_mm"])), ("gradient_scaling_drift", row!(complex!(gradwarp::GradientScalingDrift), &["rand"], inputs: &["voxel_mm"])),
    ("mechanical_vibration", row!(complex!(motion::Vibration), &["rand"], inputs: &["voxel_mm"])), ("correlated_coil_noise", row!(complex!(coils::CorrelatedCoilNoise), &["re", "im"], inputs: &["coil_covariance"])), ("emi_burst", row!(complex!(burst::EmiBurst), &["re", "im", "start"])),
    ("receiver_gain_drift", row!(complex!(receive::GainDrift), &["rand"])),
    ("adc_clipping", row!(complex!(receive::Clipping), &[])),
    ("adc_quantization", row!(complex!(receive::Quantization), &[])),
    ("antialias_rolloff", row!(gather!(windows::Antialias), &["re", "im"])),
    ("coil_dropout", row!(complex!(coils::CoilDropout), &["rand"], multicoil: true)),
    ("b1_transmit", row!(core_gather!(transmit::B1Transmit), &["rand"], inputs: &["voxel_mm", "kappa_map"])),
    ("dielectric_b1", row!(core_gather!(transmit::DielectricB1), &[], inputs: &["voxel_mm"])), ("imperfect_fat_sat", row!(core_op!(transmit_prep::ImperfectFatSat), &["rand", "fat"], inputs: &["voxel_mm", "fat_map", "b0_map_hz"])), ("imperfect_inversion", row!(core_op!(transmit_prep::ImperfectInversion), &[], inputs: &["voxel_mm", "qmaps.t1", "qmaps.t2", "qmaps.pd"])),
    ("sar_limited_flip", row!(complex!(sar::SarLimitedFlip), &[], inputs: &["voxel_mm"])), ("fov_foldover", row!(core_op!(fold::FovFoldover), &[])), ("tse_t2_blur", row!(complex!(sequence::TseT2Blur), &[])),
    ("t1_shot_blur", row!(complex!(sequence::T1ShotBlur), &[])), ("offres_blur_noncartesian", row!(complex!(offres::OffresBlur), &["rand"])),
    ("slice_crosstalk", Row::Refused("['multislice_2d']", "a single 2-D slice has no neighbouring slice to saturate it (the digital twin's rf_crosstalk stage is the in-plane proxy)")),
    ("through_plane_pve", Row::Refused(MS_VOL, "it needs the slice axis D to average across; slice_pve is the 2-D readout-blur proxy")),
    ("spin_history", Row::Refused(MS_VOL, "spin history moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("off_resonance_slice_shift", Row::Refused(MS_VOL, "the slice-select shift moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("gfactor_noise", row!(complex!(sense::GfactorNoise), &["csm", "re", "im"], inputs: SENSE_INPUTS)),
    ("pi_residual_aliasing", row!(complex!(sense_pi::PiResidualAliasing), &["csm", "eps"], inputs: SENSE_INPUTS, multicoil: true)),
    ("cs_recon_artifacts", row!(complex!(cs::CsRecon), &["lines"])),
    ("recon_apodization", row!(complex!(windows::Apodization), &[])), ("zero_fill_interp", row!(complex!(windows::ZeroFill), &[])), ("gradwarp_residual", row!(gather!(gradwarp::GradwarpResidual), &["randn"], inputs: &["voxel_mm"])),
    ("field_contrast", row!(core_op!(field_contrast::FieldContrast), &[], inputs: &["qmaps.t1", "qmaps.t2", "qmaps.pd"])),
];

#[rustfmt::skip]
const CORE: &[(&str, Row)] = &[
    ("gaussian_noise", row!(core_op!(noise::CoreGaussian), &["re", "im"], pooled: true)),
    ("rician_noise", row!(core_op!(noise::CoreRician), &["re", "im"], pooled: true)),
    ("gaussian_blur", row!(core_op!(blur::CoreGaussianBlur), &[])),
    ("kspace_undersample", row!(complex!(undersample::CoreUndersample), &["perm"])),
    ("motion", row!(complex!(motion::CoreMotion), &["perm", "rand"])),
    ("bias_field", row!(core_op!(level::CoreBiasField), &["rand"])),
    ("gamma", row!(core_op!(level::CoreGamma), &["rand"])),
    ("contrast", row!(core_op!(level::CoreContrast), &["rand"], pooled: true)),
];

#[rustfmt::skip]
const TWIN: [&str; 14] = [
    "b0", "b0_distortion", "b1", "chemical_shift", "eddy_current", "gibbs",
    "gradient_nonlinearity", "magic_angle", "motion", "noise", "rf_crosstalk", "rf_zipper",
    "spike_noise", "undersampling",
];

fn row(source: Source, name: &str) -> Option<Row> {
    let find = |t: &[(&str, Row)]| t.iter().find(|(n, _)| *n == name).map(|(_, e)| *e);
    match source {
        Source::Registry => find(REGISTRY),
        Source::Core => find(CORE),
        Source::Twin => TWIN.contains(&name).then_some(Row::Ported(Op::BASE)),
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
    Refused,
}

pub fn status(source: Source, name: &str) -> Option<Status> {
    row(source, name).map(|e| match e {
        Row::Ported(_) => Status::Ported,
        Row::Refused(..) => Status::Refused,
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

/// The owner's refusal of a refused row.
fn refusal(name: &str, modes: &str, detail: &str) -> Error {
    Error::Value(format!(
        "axis {name:?} has no 2-D slice implementation (supported: {modes}); this transform \
         degrades each slice independently: {detail}"
    ))
}

pub(super) fn lookup(source: Source, name: &str) -> Result<Op> {
    match row(source, name).ok_or_else(|| unknown(source, name))? {
        Row::Ported(op) => Ok(op),
        Row::Refused(modes, detail) => Err(refusal(name, modes, detail)),
    }
}

/// The named inputs `(source, name)` reads; the refusal of an unknown or refused name.
pub fn declared_inputs(source: Source, name: &str) -> Result<&'static [&'static str]> {
    lookup(source, name).map(|op| op.inputs)
}

/// One `(source, name)` of the table with its status, options (when ported) and reason.
pub struct Listed {
    pub source: Source,
    pub name: &'static str,
    pub status: Status,
    pub opts: Vec<&'static str>,
    pub reason: Option<String>,
}

/// Every name of every source, in the owners' order.
pub fn listing() -> Vec<Listed> {
    let mut out = Vec::new();
    for source in [Source::Registry, Source::Core, Source::Twin] {
        for name in names(source) {
            let Some(e) = row(source, name) else {
                continue;
            };
            let (status, opts, reason) = match e {
                Row::Ported(op) => (Status::Ported, op.names(), None),
                Row::Refused(modes, detail) => (
                    Status::Refused,
                    Vec::new(),
                    Some(refusal(name, modes, detail).to_string()),
                ),
            };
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
