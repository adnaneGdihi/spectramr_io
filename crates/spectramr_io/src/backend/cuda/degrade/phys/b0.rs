//! D10 `b0`, D23 `concomitant_phase` and D11 `bias` on the device. D10: the host's checks, draw and coefficients (`field_maps::b0_setup`),
//! then two launches: the squared forward differences of the polynomial map with an exact
//! per-sample peak, and one pass multiplying by `cis(π f)` and the dephasing dropout (the map
//! rebuilt per element in the host's float32 order, bitwise; `sincosf`/`expf` against libm). A
//! real input is the lifted op's magnitude. Workspace: `g` in `field`, the coefficients in `tab`.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::field_maps::{B0, b0_setup};
use crate::degrade::level::{Bias, bias_tables};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::phase::{Concomitant, concomitant_setup};
use crate::degrade::twin_steps::b1_alpha;
use crate::degrade::{Call, Ctx};

use super::regions::{Tables, Ws};
use super::{Dev, Io, Opts, Outcome, Ph, u};

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(Ws::new(call.shape, 0).bytes)
}

/// A real input's lifted identity: `|x|`; a complex one is copied by the caller.
pub(super) fn lifted_identity(ph: &Ph, io: Io) -> Result<Outcome> {
    if !io.real {
        return Ok(Outcome::Identity);
    }
    let n = ph.dev.elems();
    ph.run(
        "ph_fabs",
        n,
        &mut [Arg::P(io.x), Arg::P(io.out), Arg::L(n as u64)],
    )?;
    Ok(Outcome::Written)
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    run_with(dev, ctx, &bind(&B0::SPEC, opts, B0::read)?, io)
}

pub(super) fn run_with(dev: &Dev, ctx: &Ctx, o: &B0, io: Io) -> Result<Outcome> {
    let ph = Ph::new(dev)?;
    let Some((strength, coef)) = b0_setup(o, ctx)? else {
        return lifted_identity(&ph, io);
    };
    let [b, c, h, w] = dev.shape;
    let ws = Ws::new(dev.shape, 0);
    ph.check(&ws)?;
    let mut t = Tables::new();
    let at_c = t.push(&coef);
    let base = t.upload(&ph, &ws)?;
    let coef = base + 4 * at_c as u64;
    let (g, peak) = (ph.at(ws.field), ph.at(ws.peak()));
    dev.l.zero(peak, 4 * b)?;
    let mut a = [Arg::P(coef), u(b), u(h), u(w), Arg::P(g), Arg::P(peak)];
    ph.run("b0_grad", b * h * w, &mut a)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(coef),
        Arg::P(g),
        Arg::P(peak),
        u(c),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(-(4.0 * strength) as f32),
    ];
    ph.run("b0_apply", n, &mut a)?;
    Ok(Outcome::Written)
}

/// D23 `concomitant_phase`: `z cis(c r²)` in the image, the axes from the host's setup.
pub(super) fn concomitant(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&Concomitant::SPEC, opts, Concomitant::read)?;
    let (y, x, coef) = concomitant_setup(&o, ctx)?;
    let [_, _, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ws = Ws::new(dev.shape, 0);
    ph.check(&ws)?;
    let mut t = Tables::new();
    let at = t.push(&[y, x].concat());
    let ax = t.upload(&ph, &ws)? + 4 * at as u64;
    let n = dev.elems();
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(ax),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(coef),
    ];
    ph.run("cc_apply", n, &mut a)?;
    Ok(Outcome::Written)
}

/// D11 `bias`: the host's column and row cosines (`level::bias_tables`), the gain
/// `exp(f32(θ max_log_b) cx cy)` per sample, one multiply (a real input's `|x f|`).
/// D11's `B (H + W)` column and row cosines outgrow the shared table region, so they take aux.
fn bias_ws(shape: [usize; 4]) -> Ws {
    let [b, _, h, w] = shape;
    Ws::with_aux(shape, 0, 4 * b * (h + w))
}

pub(super) fn bias_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(bias_ws(call.shape).bytes)
}

pub(super) fn bias(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&Bias::SPEC, opts, Bias::read)?;
    let scale = (ctx.theta * o.max_log_b) as f32;
    gain(dev, ctx, io, ("bs_field", scale, 0.0, 0.0))
}

/// The twin's b1 stage: `bias`'s cosines under the flip-angle gain at `s`.
pub(super) fn b1(dev: &Dev, ctx: &Ctx, s: f32, io: Io) -> Result<Outcome> {
    let (alpha, den) = b1_alpha();
    gain(dev, ctx, io, ("bs_b1", s, alpha, den))
}

/// `x` times `kernel`'s gain of the call's `bias` cosines (arguments `scale`, then `alpha` and
/// `den` for the b1 gain).
fn gain(
    dev: &Dev,
    ctx: &Ctx,
    io: Io,
    (kernel, scale, alpha, den): (&str, f32, f32, f32),
) -> Result<Outcome> {
    let (cx, cy) = bias_tables(ctx, "rand")?;
    let [b, c, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ws = bias_ws(dev.shape);
    ph.check(&ws)?;
    let tab = ph.at(ws.aux);
    dev.l.upload(tab, &[cx, cy].concat())?;
    let f = ph.at(ws.field);
    let mut a = [
        Arg::P(tab),
        u(b),
        u(h),
        u(w),
        Arg::F(scale),
        Arg::F(alpha),
        Arg::F(den),
        Arg::P(f),
    ];
    ph.run(kernel, b * h * w, &mut a)?;
    ph.mul(io, f, c, true)?;
    Ok(Outcome::Written)
}
