//! The digital twin's chain on device batches: the host's schedule and per-stage contexts
//! (`degrade::twin::{schedule, each_stage}`) and each stage's plan (`degrade::twin_steps::step`),
//! run by the device bodies of the ops they name. Stages alternate between the output and a
//! ping buffer, so a stage never reads what it writes; a stage that leaves its input unchanged
//! does not swap. A field stage runs its op's device body (`phys::fields`).

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::Opts;
use crate::backend::cuda::degrade::{Call, Dev, Outcome, kplan, krf, noise, ops, phys, rigid};
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::error::{Error, Result};
use crate::degrade::twin_levels::Levels;
use crate::degrade::twin_stage::Stage;
use crate::degrade::twin_steps::{Field, PLANNED, Step, step};
use crate::degrade::{Ctx, op, twin, twin_kwargs};

/// The ops' own regions (the largest any stage takes), then the ping buffer (`B C H W` complex).
pub(super) fn extra(call: &Call, opts: Opts, l: &Launch, ws: &WsCtx) -> Result<usize> {
    let [b, c, h, _] = call.shape;
    let ops = rigid::rigid_extra(call, opts, l, ws)?
        .max(phys::fields::extra(call, l, ws)?)
        .max(8 * b * c * h)
        .max(4 * b);
    Ok(ops.div_ceil(256) * 256 + 8 * call.shape.iter().product::<usize>())
}

/// The device stages, in the twin's order.
pub(super) fn names() -> impl Iterator<Item = &'static str> {
    PLANNED.into_iter().map(Stage::name)
}

/// `stages` (the call's axis, then its chain) on `x` into `out`.
pub(super) fn chain(
    dev: &Dev,
    ctx: &Ctx,
    stages: &[&str],
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let lv = op::bind(&twin_kwargs::SPEC, opts, Levels::read)?;
    let sched = twin::schedule(ctx, stages)?;
    scheduled(dev, ctx, &lv, &sched, (x, out), &DevSide::default()).map(|(o, _)| o)
}

/// Device buffers for the twin's side outputs, each 0 when not wanted: the applied B0 field and
/// PE shift (`float32 (B, H, W)`) and the undersampling line mask (`float32 (H,)`).
#[derive(Clone, Copy, Default)]
pub struct DevSide {
    pub b0_hz: u64,
    pub pe: u64,
    pub mask: u64,
}

/// Which side outputs the call wrote (known on the host from the schedule: no device read).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SideFired {
    pub b0: bool,
    pub mask: bool,
}

/// The twin's `sched` (each stage at its own factor) on `x` into `out`, writing the side outputs
/// `side` asks for: the body of [`chain`] and of a planned twin (`twin_plan::planned`).
pub(super) fn scheduled(
    dev: &Dev,
    ctx: &Ctx,
    lv: &Levels,
    sched: &[(Stage, f64)],
    (x, out): (u64, u64),
    side: &DevSide,
) -> Result<(Outcome, SideFired)> {
    if let Some((s, _)) = sched.iter().find(|(s, _)| !PLANNED.contains(s)) {
        return Err(Error::Unsupported(format!(
            "twin_native/{} has no CUDA stage yet; the device chain runs {:?}",
            s.name(),
            names().collect::<Vec<_>>()
        )));
    }
    let [b, c, h, _] = dev.shape;
    let ops_bytes = dev.lay.extra_bytes - 8 * dev.elems();
    debug_assert!(ops_bytes >= 8 * b * c * h);
    let ping = dev.at(dev.lay.extra + ops_bytes);
    let n_noise = twin::noise_count(ctx);
    let mut cur = x;
    let mut fired = SideFired::default();
    twin::each_stage(ctx, sched, |sub, stage| {
        let next = if cur == out { ping } else { out };
        let st = step(sub, lv, stage, n_noise)?;
        if let (Step::K(p), Stage::Undersampling) = (&st, stage)
            && let Some(m) = p.line_mask()
        {
            fired.mask = true;
            if side.mask != 0 {
                dev.l.upload(side.mask, m)?;
            }
        }
        let keep = match &st {
            Step::Field(Field::B0Distortion(_)) => {
                fired.b0 = true;
                (side.b0_hz != 0).then_some((side.b0_hz, side.pe))
            }
            _ => None,
        };
        let outcome = run(dev, sub, st, (cur, next), keep)?;
        if matches!(outcome, Outcome::Written | Outcome::Computed) {
            cur = next;
        }
        Ok(())
    })?;
    if cur == x {
        return Ok((Outcome::Unchanged, fired));
    }
    if cur != out {
        dev.l.copy(out, cur, 8 * dev.elems())?;
    }
    Ok((Outcome::Computed, fired))
}

fn run(
    dev: &Dev,
    sub: &Ctx,
    step: Step,
    io: (u64, u64),
    keep_b0: Option<(u64, u64)>,
) -> Result<Outcome> {
    match step {
        Step::Rigid(o, scale) => rigid::rigid_with(dev, sub, &o, scale, io),
        Step::Window(w) => ops::window(dev, w, io),
        Step::Spike(o) => krf::spike_with(dev, sub, &o, io),
        Step::Tones(Some(t)) => krf::tones(dev, &t, io),
        Step::Noise(o) => noise::cg_with(dev, sub, &o, io),
        Step::K(p) => kplan::run(dev, p, io),
        Step::Tones(None) | Step::Skip => Ok(Outcome::Unchanged),
        Step::Field(f) => phys::fields::run(dev, sub, &f, io, keep_b0),
    }
}
