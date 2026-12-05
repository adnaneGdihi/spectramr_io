//! The 92 `(source, axis)` names, each ported (with its kernel, options and draws), planned (its
//! port family) or refused (the owner's reason). Names and order are the owners':
//! `registry._ORDER`, `DEGRADATION_LIBRARY`, `NATIVE_DEGRADATION_AXES`; `test_degrade_table.py`
//! checks them against the live Python tables.

use super::super::core::error::{Error, Result};
use super::{Applied, C32, Ctx, DataMut};
use super::{coils, interference, level, lines, noise, receive, undersample};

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
pub type CoreOp = fn(&Ctx, DataMut) -> Result<Applied>;

#[derive(Clone, Copy)]
pub enum Kernel {
    /// On `_ensure_complex(x)` in place; a real input gets `|y|` back.
    Complex(ComplexOp),
    /// On the magnitude (`|x|`, or a real `x` as it is); a complex input gets its phase back.
    Magnitude(MagOp),
    /// On `x` in its own dtype.
    Core(CoreOp),
}

#[derive(Clone, Copy)]
pub struct Op {
    pub kernel: Kernel,
    pub opts: &'static [&'static str],
    pub draws: &'static [&'static str],
    pub multicoil: bool,
    /// Reads [`super::Pool`]: a statistic over the call or per sample.
    pub pooled: bool,
}

#[derive(Clone, Copy)]
enum Entry {
    Ported(Op),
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
        multicoil: false,
        pooled: false,
    })
}

/// `e` with its statistic pooled as the call states.
const fn pooled(e: Entry) -> Entry {
    match e {
        Entry::Ported(o) => Entry::Ported(Op { pooled: true, ..o }),
        other => other,
    }
}

use Entry::Planned as P;
const NO_DEPTH: &str =
    "a single slice has no entry depth, so there is no inflow gradient to simulate";
const MS_VOL: &str = "['multislice_2d', 'volume_3d']";

#[rustfmt::skip]
const REGISTRY: [(&str, Entry); 70] = [
    ("complex_gaussian", op(Kernel::Complex(noise::complex_gaussian), &["snr_max_db", "snr_min_db"], &["re", "im"])),
    ("rician", op(Kernel::Magnitude(noise::rician), &["sigma_max"], &["eta1", "eta2"])),
    ("emi", P("ii")),
    ("cartesian_undersamp", op(Kernel::Complex(undersample::cartesian), &["R_max", "center_fraction"], &["perm"])),
    ("vd_undersamp", P("ii")),
    ("vd_cartesian", P("ii")), ("radial_undersamp", P("ii")), ("rigid_motion", P("iii")),
    ("pulsatile_motion", P("iii")), ("translation_drift", P("iii")), ("sudden_motion", P("iii")),
    ("random_motion", P("iii")),
    ("nyquist_ghost", op(Kernel::Complex(lines::nyquist_ghost), &["max_phase_rad"], &[])),
    ("gibbs", P("ii")), ("b0", P("iv")),
    ("b0_geometric_distortion", P("iv")),
    ("bias", op(Kernel::Complex(level::bias), &["max_log_b"], &["rand"])),
    ("t2star_blur", P("ii")), ("slice_pve", P("vii")), ("eddy", P("iii")),
    ("spike", op(Kernel::Complex(interference::spike_noise), &["max_probability", "probability"], &["rand"])),
    ("chemical_shift", P("iv")), ("susceptibility", P("iv")), ("coil_miscal", P("iv")),
    ("geometric_warp", P("vi")), ("gradient_nonlinearity", P("vi")), ("magic_angle", P("iv")),
    ("concomitant_phase", P("iii")),
    ("partial_fourier", op(Kernel::Complex(lines::partial_fourier), &["min_fraction"], &[])),
    ("iq_ghost", P("ii")),
    ("stimulated_echo", P("ii")), ("resolution_snr", P("ii")), ("respiratory_motion", P("iii")),
    ("local_intermittent_motion", P("iii")), ("metal_artifact", P("iv")),
    ("chemical_shift_phase", P("iv")), ("flow_ghosts", P("iii")), ("flow_voids", P("vii")),
    ("inflow_enhancement", Entry::Refused(MS_VOL, NO_DEPTH)),
    ("b0_drift", P("iv")), ("gradient_delay", P("iii")), ("gradient_scaling_drift", P("vi")),
    ("mechanical_vibration", P("iii")), ("correlated_coil_noise", P("v")), ("emi_burst", P("ii")),
    ("receiver_gain_drift", op(Kernel::Complex(receive::gain_drift), &["drift_max", "step_max_db"], &["rand"])),
    ("adc_clipping", op(Kernel::Complex(receive::clipping), &["depth", "min_clip_level"], &[])),
    ("adc_quantization", op(Kernel::Complex(receive::quantization), &["min_enob"], &[])),
    ("antialias_rolloff", P("ii")),
    ("coil_dropout", Entry::Ported(Op { kernel: Kernel::Complex(coils::coil_dropout), opts: &["mode", "n_coils", "max_fraction"], draws: &["rand"], multicoil: true, pooled: false })),
    ("b1_transmit", P("iv")),
    ("dielectric_b1", P("iv")), ("imperfect_fat_sat", P("vii")), ("imperfect_inversion", P("vii")),
    ("sar_limited_flip", P("vii")), ("fov_foldover", P("ii")), ("tse_t2_blur", P("vii")),
    ("t1_shot_blur", P("vii")), ("offres_blur_noncartesian", P("iv")),
    ("slice_crosstalk", Entry::Refused("['multislice_2d']", "a single 2-D slice has no neighbouring slice to saturate it (the digital twin's rf_crosstalk stage is the in-plane proxy)")),
    ("through_plane_pve", Entry::Refused(MS_VOL, "it needs the slice axis D to average across; slice_pve is the 2-D readout-blur proxy")),
    ("spin_history", Entry::Refused(MS_VOL, "spin history moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("off_resonance_slice_shift", Entry::Refused(MS_VOL, "the slice-select shift moves or mixes content between slices, so it needs the slice axis; a lone 2-D slice has no neighbours")),
    ("gfactor_noise", P("v")), ("pi_residual_aliasing", P("v")), ("cs_recon_artifacts", P("vii")),
    ("recon_apodization", P("ii")), ("zero_fill_interp", P("ii")), ("gradwarp_residual", P("vi")),
    ("field_contrast", P("vii")),
];

#[rustfmt::skip]
const CORE: [(&str, Entry); 8] = [
    ("gaussian_noise", pooled(op(Kernel::Core(noise::core_gaussian), &[], &["re", "im"]))),
    ("rician_noise", pooled(op(Kernel::Core(noise::core_rician), &[], &["re", "im"]))),
    ("gaussian_blur", P("ii")),
    ("kspace_undersample", P("ii")),
    ("motion", P("iii")),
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
        Source::Twin => TWIN.contains(&name).then_some(Entry::Planned("tw")),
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

pub(super) fn lookup(source: Source, name: &str) -> Result<Op> {
    match entry(source, name).ok_or_else(|| unknown(source, name))? {
        Entry::Ported(op) => Ok(op),
        Entry::Planned(fam) => Err(Error::Unsupported(format!(
            "{}/{name} is not ported to the native plane yet (planned, family {fam})",
            source.label()
        ))),
        Entry::Refused(modes, detail) => Err(Error::Value(format!(
            "axis {name:?} has no 2-D slice implementation (supported: {modes}); this transform \
             degrades each slice independently: {detail}"
        ))),
    }
}
