//! Per-line pose plans on device batches (`kpose.cu`): each used pose is rendered into the ping
//! region (or is `x` itself), transformed, and its lines gathered into the k-space buffer; the
//! plan's shift runs on the gathered k-space ([`kplan::on_fft`]), then one inverse transform. A
//! pose costs one 2-D transform (the host's finite path takes the phase-encode axis alone).

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::{Opts, u};
use crate::backend::cuda::degrade::{Call, Dev, Outcome, kplan};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::kplan::{Domain, Factors, KPlan, Phase};
use crate::degrade::kspace::{Per, centred_freqs};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::poses::{Poses, Render, Shift};
use crate::degrade::{Ctx, regional, respiratory, warp};
use crate::kernels::math::axis::linspace_f32;

/// The ping region a pose is rendered into (`B C H W` complex).
pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(8 * call.shape.iter().product::<usize>())
}

/// `plan` on complex `(x, out)`.
pub(super) fn run(dev: &Dev, plan: Option<Poses>, (x, out): (u64, u64)) -> Result<Outcome> {
    let Some(Poses {
        lines,
        render,
        shift,
        ..
    }) = plan
    else {
        return Ok(Outcome::Unchanged);
    };
    let [b, c, h, w] = dev.shape;
    let total = dev.elems();
    let (kbuf, ping) = (dev.at(dev.lay.buf), dev.at(dev.lay.extra));
    let s = (1.0 / (h * w) as f64) as f32;
    // The shift folds the pair's scale into its multiply; without one the gather does.
    let gather_s = if shift.is_some() { 1.0 } else { s };
    match &lines {
        None => {
            dev.fft(x, kbuf, false)?;
            if shift.is_none() {
                // The host still round-trips through k-space (a NaN spreads): scale only.
                let one = KPlan::Mul(Factors::Real(vec![1.0; h]), Per::Line, Domain::Always);
                kplan::on_fft(dev, one, kbuf)?;
            }
        }
        Some(lines) => {
            let mut tab: Vec<f32> = lines.iter().map(|&p| p as f32).collect();
            tab.extend(linspace_f32(-1.0, 1.0, w));
            tab.extend(linspace_f32(-1.0, 1.0, h));
            match &render {
                Render::Pulse { env, .. } => tab.extend(env),
                Render::Region { region, .. } => {
                    tab.extend(centred_freqs(h));
                    tab.extend(centred_freqs(w));
                    tab.extend(region.iter().flatten());
                }
                Render::Scale { .. } => {}
                Render::Drift { eps, cy, cx } => {
                    tab.extend(cy);
                    tab.extend(cx);
                    tab.extend(eps.iter().flatten().flatten());
                }
            }
            let t = dev.table(&tab)?;
            let mut used = lines.clone();
            used.sort_unstable();
            used.dedup();
            for p in used {
                let pose = match pose_args(&render, p) {
                    Some((mode, a, flag, vy, vx)) => {
                        let mut args = [
                            Arg::P(x),
                            Arg::P(ping),
                            Arg::P(t),
                            u(c),
                            u(h),
                            u(w),
                            Arg::L(total as u64),
                            Arg::U(mode),
                            Arg::F(a),
                            Arg::U(flag),
                            Arg::F(vy),
                            Arg::F(vx),
                        ];
                        dev.run("pz_render", total, &mut args)?;
                        ping
                    }
                    None => x,
                };
                dev.fft(pose, ping, false)?;
                let mut args = [
                    Arg::P(ping),
                    Arg::P(kbuf),
                    Arg::P(t),
                    u(p),
                    u(h),
                    u(w),
                    Arg::L(total as u64),
                    Arg::F(gather_s),
                ];
                dev.run("pz_gather", total, &mut args)?;
            }
        }
    }
    if let Some(Shift { along_pe, d }) = shift {
        // Always the full transform here: equal to the host's hybrid space for finite input
        // within the FFT pair, and the owner's NaN spread for non-finite input.
        let zero = vec![0.0; b * h];
        let d = d.repeat(b);
        let ph = if along_pe {
            Phase::PeRo(d, zero)
        } else {
            Phase::PeRo(zero, d)
        };
        kplan::on_fft(dev, KPlan::Ramp(ph), kbuf)?;
    }
    dev.fft(kbuf, out, true)?;
    Ok(Outcome::Computed)
}

/// `pz_render`'s `(mode, a, flag, vy, vx)` for pose `p`, or `None` for the image itself (the
/// drift's flag is the pose, whose `(ε_y, ε_x)` per sample the table holds).
fn pose_args(render: &Render, p: usize) -> Option<(u32, f32, u32, f32, f32)> {
    match render {
        Render::Pulse { amp, .. } => Some((0, amp[p], 0, 1.0, 1.0)),
        Render::Scale { f, ap_pe } => f[p].map(|f| (1, f, u32::from(*ap_pe), 1.0, 1.0)),
        Render::Region { peak, vy, vx, .. } => (p != 0).then_some((2, *peak, 0, *vy, *vx)),
        Render::Drift { .. } => Some((3, 0.0, p as u32, 1.0, 1.0)),
    }
}

macro_rules! pose_ops {
    ($( $f:ident($t:ty) = $plan:path ),* $(,)?) => {$(
        pub(super) fn $f(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
            let o = bind(&<$t>::SPEC, opts, <$t>::read)?;
            run(dev, $plan(&o, ctx)?, io)
        }
    )*};
}
pose_ops!(
    pulsatile(warp::Pulsatile) = warp::pulsatile_plan,
    respiratory(respiratory::RespiratoryMotion) = respiratory::respiratory_plan,
    local_intermittent(regional::LocalIntermittent) = regional::local_intermittent_plan,
);
