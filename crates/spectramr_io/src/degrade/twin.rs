//! The digital twin's native stages (`twin_native/<axis>`, `DigitalTwinSimulator._native_stages`
//! run by `sim2rank_twin_source._TwinAxis` with every other axis at cf 0) as one chain over the
//! registry's kernels. Each stage builds an op's options from the twin's levels ([`Levels`]) at the
//! twin's θ (the corruption factor, unclamped), run in the twin's order (`twin_stage::ORDER`); the receiver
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
//! | rf_zipper | `emi`'s tone kernel, one tone at `(rf_zipper_location - 0.5) W` px, ratio `rf_zipper_intensity θ` ([`interference::zipper_plan`]) |
//! | noise | `complex_gaussian`, `snr_max_db = CLEAN_DB`, `snr_min_db = 6.9897 + 15 u` |
//! | undersampling | the twin's own band ([`undersample::twin_plan`]) at `1 + (acceleration - 1) θ` |
//! | rf_crosstalk | the σ = 2 px Gaussian window mixed in at `crosstalk_fraction θ` ([`windows::rf_crosstalk_window`]) |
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
use super::markers::{Embedded, embed};
use super::twin_levels::Levels;
use super::twin_side::TwinSide;
use super::twin_stage::{Stage, ordered};
use super::twin_steps::{Step, run_step, step};
use super::{Applied, C32, Ctx};

/// `RECEIVER_SNR_CLEAN_DB`, the receiver noise's clean anchor (`receiver_noise.py`).
pub(crate) const CLEAN_DB: f64 = 96.9897;

/// The twin's default `snr_range`, `(snr_min, snr_max)` dB; the option parser takes no tuple.
pub(super) const SNR_DB: (f64, f64) = (6.9897, 21.9897);

/// `simulate_b1_bias_field`'s default `nominal_alpha`, the flip angle the b1 gain is taken at.
pub(super) const B1_ALPHA: f64 = std::f64::consts::FRAC_PI_2;

/// `magic_angle_tissue_class`'s default.
pub(super) const TISSUE_CLASS: &str = "msk";

/// `stages` of the twin on `x` into `out` (complex, `ctx.shape`), every stage at `ctx.theta`;
/// the receiver noise stays at its clean anchor unless `noise` is among them.
pub(super) fn chain(
    ctx: &Ctx,
    lv: &Levels,
    stages: &[&str],
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    run(ctx, lv, &schedule(ctx, stages)?, x, out)
}

/// The chain's stages in the twin's order, each at its corruption factor.
pub(crate) fn schedule(ctx: &Ctx, stages: &[&str]) -> Result<Vec<(Stage, f64)>> {
    let noise = stages.contains(&"noise");
    Ok(ordered(stages)?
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
        .collect())
}

/// The twin's stages in `sched` order, each at its own corruption factor (`_get_effective_cf`).
pub(super) fn run(
    ctx: &Ctx,
    lv: &Levels,
    sched: &[(Stage, f64)],
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    run_side(ctx, lv, sched, x, out, &mut TwinSide::default())
}

/// [`run`], collecting the outputs a [`TwinSide`] asks for.
pub(crate) fn run_side(
    ctx: &Ctx,
    lv: &Levels,
    sched: &[(Stage, f64)],
    x: &[C32],
    out: &mut [C32],
    side: &mut TwinSide,
) -> Result<Applied> {
    out.copy_from_slice(x);
    let n_noise = noise_count(ctx);
    let mut embedded = side.markers.is_none();
    if let Some((spec, coil)) = &side.markers {
        let c = coil.as_ref().map(|(d, bc)| (d.as_slice(), *bc));
        side.joint_clean = Some(embed(spec, ctx.shape, x, c, ctx.threads)?.joint);
    }
    each_stage(ctx, sched, |sub, stage| {
        if !embedded && stage != Stage::Motion {
            embed_into(sub, out, side)?;
            embedded = true;
        }
        run_stage(sub, lv, stage, out, n_noise, side)
    })?;
    if !embedded {
        embed_into(ctx, out, side)?;
    }
    Ok(Applied::Computed)
}

/// The call's noise normal count, `2 B (C H W)`.
pub(crate) fn noise_count(ctx: &Ctx) -> u64 {
    2 * ctx.shape[0] as u64 * ctx.per_sample() as u64
}

/// `f(sub, stage)` for each stage of `sched` under its own context: θ the stage's, draws scoped
/// to `<stage>.`, the native stream `Stream::new(call seed, "twin_stage", (stage,))`.
pub(crate) fn each_stage(
    ctx: &Ctx,
    sched: &[(Stage, f64)],
    mut f: impl FnMut(&Ctx, Stage) -> Result<()>,
) -> Result<()> {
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
        f(&sub, stage)?;
        draws.check_used()?;
    }
    Ok(())
}

/// The markers of `side` embedded in `buf` (the motion-corrupted image), keeping the prior.
fn embed_into(ctx: &Ctx, buf: &mut [C32], side: &mut TwinSide) -> Result<()> {
    if let Some((spec, coil)) = &side.markers {
        let c = coil.as_ref().map(|(d, bc)| (d.as_slice(), *bc));
        let e = embed(spec, ctx.shape, buf, c, ctx.threads)?;
        buf.copy_from_slice(&e.joint);
        side.prior = Some(Embedded {
            joint: Vec::new(),
            ..e
        });
    }
    Ok(())
}

fn run_stage(
    sub: &Ctx,
    lv: &Levels,
    stage: Stage,
    buf: &mut [C32],
    n_noise: u64,
    side: &mut TwinSide,
) -> Result<()> {
    let st = step(sub, lv, stage, n_noise)?;
    if let (true, Step::K(p)) = (side.want, &st)
        && let Some(m) = p.line_mask()
        && stage == Stage::Undersampling
    {
        side.mask = Some(m.to_vec());
    }
    run_step(sub, st, buf, side)
}
