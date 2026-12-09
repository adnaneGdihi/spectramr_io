//! The digital twin's native stages (`twin_native/<axis>`, `DigitalTwinSimulator._native_stages`
//! run by `sim2rank_twin_source._TwinAxis` with every other axis at cf 0) as one chain over the
//! registry's kernels. Each stage builds an op's options from the twin's levels ([`Levels`]) at the
//! twin's θ (the corruption factor, unclamped), run in the twin's order ([`ORDER`]); the receiver
//! noise always runs, at its clean anchor ([`CLEAN_DB`]) unless `noise` is in the chain:
//!
//! | stage | op and options |
//! |---|---|
//! | motion | `rigid_motion`, `max_translation_px = max_translation_mm s`, rotation scale `max_rotation s` (`s = motion_severity`, 1 mm voxels: the binder passes no spacing) |
//! | b0_distortion | `b0_geometric_distortion`, `max_b0_strength = b0_strength`, `dwell_time = b0_dwell_time`, `sequence = "epi"` (a plan: field scale, profile dwell and sequence) |
//! | gradient_nonlinearity | `gradient_nonlinearity`, `max_severity = gradient_nonlinearity_severity` |
//! | magic_angle | `magic_angle` with the `magic_angle_*` kwargs (markers off: the whole image is anatomy) |
//! | b1 | `bias`'s field under the gain `sin(α clamp(1 + f32(b1_strength θ) cx cy, 0.3, 1.7)) / sin α`, `α = π/2` ([`level::bias_gain`]) |
//! | b0 | `b0`, `max_strength = b0_strength` |
//! | gibbs | `gibbs`, `min_truncation_radius = gibbs_truncation` (skipped at >= 1, as the twin) |
//! | chemical_shift | `chemical_shift`, `max_shift_pixels = chemical_shift_hz W b0_dwell_time` |
//! | eddy_current | `eddy`, `linear_phase_scale = eddy_strength` |
//! | spike_noise | `spike`, `max_probability = spike_probability` |
//! | rf_zipper | `emi`'s tone kernel, one tone at `(rf_zipper_location - 0.5) W` px, ratio `rf_zipper_intensity θ` ([`interference::rf_zipper`]) |
//! | noise | `complex_gaussian`, `snr_max_db = CLEAN_DB`, `snr_min_db = 6.9897 + 15 u` |
//! | undersampling | the twin's own band ([`undersample::twin`]) at `1 + (acceleration - 1) θ` |
//! | rf_crosstalk | the σ = 2 px Gaussian window mixed in at `crosstalk_fraction θ` ([`windows::rf_crosstalk`]) |
//!
//! The twin runs its k-space stages between one FFT pair; here each op keeps its own pair, so a
//! stage differs from the twin by the op's bound plus one `FFT_RTOL` (the twin's pair).
//!
//! Draws: a stage's draws are the op's, named `<stage>.<name>` when injected (the twin's global
//! RNG in call order); natively each stage draws from its own stream, `Stream::new(call seed,
//! "twin_stage", (stage,))`, so the realisation is keyed by the call's seed (run seed, transform,
//! file_id and slice through the binder's master) and the stage. A call without a seed has no
//! stream: a native draw raises (`Ctx::stream`). The undersampling mask is drawn after the noise,
//! as the twin draws it: its permutation is sub-stream `N + 1` (`N` the call's noise normals),
//! so a slice's mask depends on the number of slices in the call. That is the twin's defect,
//! reproduced on purpose (`native/README.md`).

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::rng::{DrawId, Item};
use super::draws::Kind;
use super::twin_levels::Levels;
use super::{
    Applied, C32, Ctx, chemical, field_maps, geometric, geowarp, interference, level, magic, noise,
    phase, undersample, warp, windows,
};

/// `RECEIVER_SNR_CLEAN_DB`, the receiver noise's clean anchor (`receiver_noise.py`).
pub(super) const CLEAN_DB: f64 = 96.9897;

/// The twin's default `snr_range`, `(snr_min, snr_max)` dB; the option parser takes no tuple.
pub(super) const SNR_DB: (f64, f64) = (6.9897, 21.9897);

/// `simulate_b1_bias_field`'s default `nominal_alpha`, the flip angle the b1 gain is taken at.
pub(super) const B1_ALPHA: f64 = std::f64::consts::FRAC_PI_2;

/// `magic_angle_tissue_class`'s default.
pub(super) const TISSUE_CLASS: &str = "msk";

/// A stage of the twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Motion,
    B0Distortion,
    GradientNonlinearity,
    MagicAngle,
    B1,
    B0,
    Gibbs,
    ChemicalShift,
    EddyCurrent,
    SpikeNoise,
    RfZipper,
    Noise,
    Undersampling,
    RfCrosstalk,
}

impl Stage {
    /// The stages in the order `_native_stages` applies them.
    const ALL: [Stage; 14] = [
        Stage::Motion,
        Stage::B0Distortion,
        Stage::GradientNonlinearity,
        Stage::MagicAngle,
        Stage::B1,
        Stage::B0,
        Stage::Gibbs,
        Stage::ChemicalShift,
        Stage::EddyCurrent,
        Stage::SpikeNoise,
        Stage::RfZipper,
        Stage::Noise,
        Stage::Undersampling,
        Stage::RfCrosstalk,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Stage::Motion => "motion",
            Stage::B0Distortion => "b0_distortion",
            Stage::GradientNonlinearity => "gradient_nonlinearity",
            Stage::MagicAngle => "magic_angle",
            Stage::B1 => "b1",
            Stage::B0 => "b0",
            Stage::Gibbs => "gibbs",
            Stage::ChemicalShift => "chemical_shift",
            Stage::EddyCurrent => "eddy_current",
            Stage::SpikeNoise => "spike_noise",
            Stage::RfZipper => "rf_zipper",
            Stage::Noise => "noise",
            Stage::Undersampling => "undersampling",
            Stage::RfCrosstalk => "rf_crosstalk",
        }
    }

    /// The stage named `name`.
    pub(super) fn of(name: &str) -> Result<Stage> {
        Stage::ALL
            .into_iter()
            .find(|s| s.name() == name)
            .ok_or_else(|| {
                Error::Value(format!("the twin has no stage {name:?}; stages: {ORDER:?}"))
            })
    }
}

/// The stages' names in the order `_native_stages` applies them.
pub(super) const ORDER: [&str; 14] = {
    let mut out = [""; 14];
    let mut i = 0;
    while i < out.len() {
        out[i] = Stage::ALL[i].name();
        i += 1;
    }
    out
};

/// Validate `stages` (the axis first) and return them in the twin's order, noise always in.
fn ordered(stages: &[&str]) -> Result<Vec<Stage>> {
    for (i, s) in stages.iter().enumerate() {
        Stage::of(s)?;
        if stages[..i].contains(s) {
            return Err(Error::Value(format!("stage {s:?} is given twice")));
        }
    }
    Ok(Stage::ALL
        .into_iter()
        .filter(|s| *s == Stage::Noise || stages.contains(&s.name()))
        .collect())
}

/// `stages` of the twin on `x` into `out` (complex, `ctx.shape`), every stage at `ctx.theta`;
/// the receiver noise stays at its clean anchor unless `noise` is among them.
pub(super) fn chain(
    ctx: &Ctx,
    lv: &Levels,
    stages: &[&str],
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    let noise = stages.contains(&"noise");
    let sched: Vec<(Stage, f64)> = ordered(stages)?
        .into_iter()
        .map(|s| {
            (
                s,
                if s != Stage::Noise || noise {
                    ctx.theta
                } else {
                    0.0
                },
            )
        })
        .collect();
    run(ctx, lv, &sched, x, out)
}

/// The twin's stages in `sched` order, each at its own corruption factor (`_get_effective_cf`).
pub(super) fn run(
    ctx: &Ctx,
    lv: &Levels,
    sched: &[(Stage, f64)],
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    let names: Vec<&str> = sched.iter().map(|(s, _)| s.name()).collect();
    let given: Vec<String> = ctx.draws.names().map(str::to_owned).collect();
    if let Some(k) = given.iter().find(|k| {
        let stage = k.split_once('.').map_or("", |(s, _)| s);
        !names.contains(&stage)
    }) {
        return Err(Error::Value(format!(
            "unknown draw {k:?}: draws are named <stage>.<name> for the stages {names:?}"
        )));
    }
    out.copy_from_slice(x);
    let n_noise = 2 * ctx.shape[0] as u64 * ctx.per_sample() as u64;
    for &(stage, theta) in sched {
        let draws = ctx.draws.scoped(stage.name());
        let stream = match ctx.stream {
            Some(s) => Some(
                DrawId::TwinStage {
                    stage: stage.name(),
                }
                .stream(Item::Int(i128::from(s.seed())))?,
            ),
            None => None,
        };
        let sub = Ctx {
            theta,
            stream,
            draws: &draws,
            ..*ctx
        };
        run_stage(&sub, lv, stage, out, n_noise)?;
        draws.check_used()?;
    }
    Ok(Applied::Done)
}

/// A resampling stage `f` on a copy of `buf`, written back into it.
fn gathered(
    sub: &Ctx,
    buf: &mut [C32],
    f: impl Fn(&Ctx, &[C32], &mut [C32]) -> Result<Applied>,
) -> Result<()> {
    let x = buf.to_vec();
    f(sub, &x, buf).map(|_| ())
}

fn run_stage(sub: &Ctx, lv: &Levels, stage: Stage, buf: &mut [C32], n_noise: u64) -> Result<()> {
    match stage {
        Stage::Motion => {
            let s = lv.level("motion_severity")?.max(0.0);
            let px = lv.level("max_translation_mm")? / lv.voxel_mm()? * s;
            let o = warp::RigidMotion {
                max_translation: None,
                max_translation_px: px,
                max_rotation: None,
            };
            warp::rigid_scaled(&o, sub, buf, lv.level("max_rotation")? * s)?;
        }
        Stage::B0Distortion => {
            let o = geometric::B0Geometric {
                max_b0_strength: lv.level("b0_strength")? * lv.field_scale()?,
                b0_strength: None,
                dwell_time: lv.dwell(sub.shape[3], lv.level("b0_dwell_time")?)?,
                sequence: lv.sequence()?,
            };
            gathered(sub, buf, |c, x, y| geometric::b0_geometric(&o, c, x, y))?;
        }
        Stage::GradientNonlinearity => {
            let o = geowarp::GradientNonlinearity {
                severity: None,
                max_severity: lv.level("gradient_nonlinearity_severity")?,
            };
            gathered(sub, buf, |c, x, y| {
                geowarp::gradient_nonlinearity(&o, c, x, y)
            })?;
        }
        Stage::MagicAngle => {
            let o = magic::MagicAngle {
                te: lv.level("magic_angle_te")?,
                t2_base: lv.level("magic_angle_t2_base")?,
                t2_magic: lv.level("magic_angle_t2_magic")?,
                collagen_fraction: lv.level("magic_angle_collagen_fraction")?,
                tissue_class: Some(Meta::Str(lv.tissue_class()?)),
            };
            _ = magic::magic_angle(&o, sub, buf)?;
        }
        Stage::B1 => {
            let s = (lv.level("b1_strength")? * sub.theta * lv.b1_scale()?) as f32;
            let (alpha, den) = (B1_ALPHA as f32, B1_ALPHA.sin() as f32);
            level::bias_gain(sub, buf, "rand", |cx, cy| {
                (alpha * (1.0 + s * (cx * cy)).clamp(0.3, 1.7)).sin() / den
            })?;
        }
        Stage::B0 => {
            let o = field_maps::B0 {
                strength: None,
                max_strength: lv.level("b0_strength")? * lv.field_scale()?,
            };
            _ = field_maps::b0(&o, sub, buf)?;
        }
        Stage::Gibbs if lv.level("gibbs_truncation")? < 1.0 => {
            let o = windows::Gibbs {
                min_truncation_radius: lv.level("gibbs_truncation")?,
                truncation_fraction: None,
            };
            _ = windows::gibbs(&o, sub, buf)?;
        }
        Stage::Gibbs => {}
        Stage::ChemicalShift => {
            let w = sub.shape[3] as f64;
            let own = lv.level("chemical_shift_hz")? * w * lv.level("b0_dwell_time")?;
            let o = chemical::ChemicalShift {
                max_shift_pixels: lv.chemical_px(own)?,
                shift_pixels: None,
                b0_T: None,
                bw_per_pixel_hz: None,
                sigma_cs_ppm: chemical::SIGMA_CS_PPM,
                fat_fraction: lv.fat_fraction()?.unwrap_or(chemical::FAT_FRACTION),
            };
            _ = chemical::chemical_shift(&o, sub, buf)?;
        }
        Stage::EddyCurrent => {
            let o = phase::Eddy {
                linear_phase_scale: lv.level("eddy_strength")?,
                strength: None,
            };
            _ = phase::eddy(&o, sub, buf)?;
        }
        Stage::SpikeNoise => {
            let o = interference::SpikeNoise {
                max_probability: lv.level("spike_probability")?,
                probability: None,
            };
            _ = interference::spike_noise(&o, sub, buf)?;
        }
        Stage::RfZipper => interference::rf_zipper(
            sub,
            buf,
            lv.level("rf_zipper_location")?,
            lv.level("rf_zipper_intensity")?,
        )?,
        Stage::Noise => {
            let u = sub.draw("u", Kind::Uniform, 1, 1)?.sample(0)?[0];
            let (lo, hi) = lv.snr()?;
            let (lo, hi) = (lo as f32, hi as f32);
            let target = lo + u * (hi - lo);
            let o = noise::ComplexGaussian {
                snr_max_db: CLEAN_DB,
                snr_min_db: f64::from(target),
            };
            noise::complex_gaussian(&o, sub, buf)?;
        }
        Stage::Undersampling => {
            let r = 1.0 + (lv.level("acceleration")? - 1.0) * sub.theta;
            if lv.level("acceleration")? > 1.0 && r > 1.0 {
                let cf = lv.level("center_fraction")?;
                undersample::twin(sub, buf, r, cf, n_noise + 1)?;
            }
        }
        Stage::RfCrosstalk => windows::rf_crosstalk(sub, buf, lv.level("crosstalk_fraction")?)?,
    }
    Ok(())
}
