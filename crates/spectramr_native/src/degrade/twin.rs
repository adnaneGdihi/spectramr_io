//! The digital twin's native stages (`twin_native/<axis>`, `DigitalTwinSimulator._native_stages`
//! run by `sim2rank_twin_source._TwinAxis` with every other axis at cf 0) as one chain over the
//! registry's kernels. Each stage is a map from the twin's kwargs to an op's options at the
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
use super::super::rng::{DrawId, Item};
use super::draws::Kind;
use super::twin_kwargs::LEVELS;
use super::twin_levels as lv;
use super::{
    Applied, C32, Ctx, Opt, chemical, field_maps, geometric, geowarp, interference, level, magic,
    noise, phase, undersample, warp, windows,
};

/// `RECEIVER_SNR_CLEAN_DB`, the receiver noise's clean anchor (`receiver_noise.py`).
pub(super) const CLEAN_DB: f64 = 96.9897;

/// The twin's default `snr_range`, `(snr_min, snr_max)` dB; the option parser takes no tuple.
pub(super) const SNR_DB: (f64, f64) = (6.9897, 21.9897);

/// `simulate_b1_bias_field`'s default `nominal_alpha`, the flip angle the b1 gain is taken at.
pub(super) const B1_ALPHA: f64 = std::f64::consts::FRAC_PI_2;

/// `magic_angle_tissue_class`'s default.
pub(super) const TISSUE_CLASS: &str = "msk";

/// The stages in the order `_native_stages` applies them.
pub(super) const ORDER: [&str; 14] = [
    "motion",
    "b0_distortion",
    "gradient_nonlinearity",
    "magic_angle",
    "b1",
    "b0",
    "gibbs",
    "chemical_shift",
    "eddy_current",
    "spike_noise",
    "rf_zipper",
    "noise",
    "undersampling",
    "rf_crosstalk",
];

fn level(ctx: &Ctx, name: &str) -> Result<f64> {
    let d = LEVELS.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    ctx.opt(name, d.expect("a level the table lists"))
}

fn num(name: &str, v: f64) -> (String, Opt) {
    (name.to_owned(), Opt::Num(v))
}

/// The op options `stage` runs with, from the twin's kwargs.
fn stage_opts(ctx: &Ctx, stage: &str) -> Result<Vec<(String, Opt)>> {
    let l = |n| level(ctx, n);
    Ok(match stage {
        "magic_angle" => vec![
            num("te", l("magic_angle_te")?),
            num("t2_base", l("magic_angle_t2_base")?),
            num("t2_magic", l("magic_angle_t2_magic")?),
            num("collagen_fraction", l("magic_angle_collagen_fraction")?),
            (
                "tissue_class".to_owned(),
                Opt::Str(
                    ctx.opt_str("magic_angle_tissue_class", TISSUE_CLASS)?
                        .to_owned(),
                ),
            ),
        ],
        _ => Vec::new(),
    })
}

/// Validate `stages` (the axis first) and return them in the twin's order, noise always in.
fn ordered(stages: &[&str]) -> Result<Vec<&'static str>> {
    for (i, s) in stages.iter().enumerate() {
        if !ORDER.contains(s) {
            return Err(Error::Value(format!(
                "the twin has no stage {s:?}; stages: {ORDER:?}"
            )));
        }
        if stages[..i].contains(s) {
            return Err(Error::Value(format!("stage {s:?} is given twice")));
        }
    }
    Ok(ORDER
        .iter()
        .copied()
        .filter(|s| *s == "noise" || stages.contains(s))
        .collect())
}

/// `stages` of the twin on `x` into `out` (complex, `ctx.shape`), every stage at `ctx.theta`;
/// the receiver noise stays at its clean anchor unless `noise` is among them.
pub(super) fn chain(ctx: &Ctx, stages: &[&str], x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let sched: Vec<(&str, f64)> = ordered(stages)?
        .into_iter()
        .map(|s| {
            (
                s,
                if s != "noise" || stages.contains(&"noise") {
                    ctx.theta
                } else {
                    0.0
                },
            )
        })
        .collect();
    run(ctx, &sched, x, out)
}

/// The twin's stages in `sched` order, each at its own corruption factor (`_get_effective_cf`).
pub(super) fn run(ctx: &Ctx, sched: &[(&str, f64)], x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let names: Vec<&str> = sched.iter().map(|(s, _)| *s).collect();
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
        let draws = ctx.draws.scoped(stage);
        let opts = stage_opts(ctx, stage)?;
        let stream = match ctx.stream {
            Some(s) => Some(DrawId::TwinStage { stage }.stream(Item::Int(i128::from(s.seed())))?),
            None => None,
        };
        let sub = Ctx {
            theta,
            stream,
            opts: &opts,
            draws: &draws,
            ..*ctx
        };
        run_stage(&sub, ctx, stage, out, n_noise)?;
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

fn run_stage(sub: &Ctx, twin: &Ctx, stage: &str, buf: &mut [C32], n_noise: u64) -> Result<()> {
    match stage {
        "motion" => {
            let s = level(twin, "motion_severity")?.max(0.0);
            let px = level(twin, "max_translation_mm")? / lv::voxel_mm(twin)? * s;
            let opts = [num("max_translation_px", px)];
            let m = Ctx {
                opts: &opts,
                ..*sub
            };
            warp::rigid_scaled(&m, buf, level(twin, "max_rotation")? * s)?;
        }
        "b0_distortion" => {
            let o = geometric::B0Geometric {
                max_b0_strength: level(twin, "b0_strength")? * lv::field_scale(twin)?,
                b0_strength: None,
                dwell_time: lv::dwell(twin, level(twin, "b0_dwell_time")?)?,
                sequence: lv::sequence(twin)?,
            };
            gathered(sub, buf, |c, x, y| geometric::b0_geometric(&o, c, x, y))?;
        }
        "gradient_nonlinearity" => {
            let o = geowarp::GradientNonlinearity {
                severity: None,
                max_severity: level(twin, "gradient_nonlinearity_severity")?,
            };
            gathered(sub, buf, |c, x, y| {
                geowarp::gradient_nonlinearity(&o, c, x, y)
            })?;
        }
        "magic_angle" => _ = magic::magic_angle(sub, buf)?,
        "b1" => {
            let s = (level(twin, "b1_strength")? * sub.theta * lv::b1_scale(twin)?) as f32;
            let (alpha, den) = (B1_ALPHA as f32, B1_ALPHA.sin() as f32);
            level::bias_gain(sub, buf, "rand", |cx, cy| {
                (alpha * (1.0 + s * (cx * cy)).clamp(0.3, 1.7)).sin() / den
            })?;
        }
        "b0" => {
            let o = field_maps::B0 {
                strength: None,
                max_strength: level(twin, "b0_strength")? * lv::field_scale(twin)?,
            };
            _ = field_maps::b0(&o, sub, buf)?;
        }
        "gibbs" if level(twin, "gibbs_truncation")? < 1.0 => {
            let o = windows::Gibbs {
                min_truncation_radius: level(twin, "gibbs_truncation")?,
                truncation_fraction: None,
            };
            _ = windows::gibbs(&o, sub, buf)?;
        }
        "gibbs" => {}
        "chemical_shift" => {
            let w = twin.shape[3] as f64;
            let own = level(twin, "chemical_shift_hz")? * w * level(twin, "b0_dwell_time")?;
            let o = chemical::ChemicalShift {
                max_shift_pixels: lv::chemical_px(twin, own)?,
                shift_pixels: None,
                b0_T: None,
                bw_per_pixel_hz: None,
                sigma_cs_ppm: chemical::SIGMA_CS_PPM,
                fat_fraction: lv::fat_fraction(twin)?.unwrap_or(chemical::FAT_FRACTION),
            };
            _ = chemical::chemical_shift(&o, sub, buf)?;
        }
        "eddy_current" => {
            let o = phase::Eddy {
                linear_phase_scale: level(twin, "eddy_strength")?,
                strength: None,
            };
            _ = phase::eddy(&o, sub, buf)?;
        }
        "spike_noise" => {
            let o = interference::SpikeNoise {
                max_probability: level(twin, "spike_probability")?,
                probability: None,
            };
            _ = interference::spike_noise(&o, sub, buf)?;
        }
        "rf_zipper" => interference::rf_zipper(
            sub,
            buf,
            level(twin, "rf_zipper_location")?,
            level(twin, "rf_zipper_intensity")?,
        )?,
        "noise" => {
            let u = sub.draw("u", Kind::Uniform, 1, 1)?.sample(0)?[0];
            let (lo, hi) = lv::snr(twin)?;
            let (lo, hi) = (lo as f32, hi as f32);
            let target = lo + u * (hi - lo);
            let o = noise::ComplexGaussian {
                snr_max_db: CLEAN_DB,
                snr_min_db: f64::from(target),
            };
            noise::complex_gaussian(&o, sub, buf)?;
        }
        "undersampling" => {
            let r = 1.0 + (level(twin, "acceleration")? - 1.0) * sub.theta;
            if level(twin, "acceleration")? > 1.0 && r > 1.0 {
                let cf = level(twin, "center_fraction")?;
                undersample::twin(sub, buf, r, cf, n_noise + 1)?;
            }
        }
        "rf_crosstalk" => windows::rf_crosstalk(sub, buf, level(twin, "crosstalk_fraction")?)?,
        _ => unreachable!("ordered() admits only the stages above"),
    }
    Ok(())
}
