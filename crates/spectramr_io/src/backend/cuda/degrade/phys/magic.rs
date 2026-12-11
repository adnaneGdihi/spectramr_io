//! D18 `magic_angle` on the device: the host's draw and scalars (`magic::magic_setup`), then the
//! anatomy support (`ph_supmag`, an exact atomic peak and count), its float32 CDF from a
//! fixed-order float64 scan per sample, the patch centres by binary search of that CDF (the
//! host's `partition_point`), and the modulation, applied as a gather op (`|x m|` for a real
//! input). The CDF's float64 rounding differs from the host's serial sum only past float32's
//! resolution, so a patch centre could move only at an exact tie.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::magic::{MagicAngle, Scalars, foreground, magic_setup};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::math::axis::linspace_f32;

use super::maps::affine;
use super::regions::{Tables, Ws};
use super::{Dev, Io, Opts, Outcome, Ph, u};

const SLOTS: usize = 64;
const SCAN_T: u32 = 1024;

fn ws(shape: [usize; 4]) -> Ws {
    // aux: patches `[B][64]` of float4, then the counts and patch numbers `[2 B]`.
    let b = shape[0];
    Ws::with_aux(shape, b, 16 * b * SLOTS + 8 * b)
}

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(ws(call.shape).bytes)
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    run_with(
        dev,
        ctx,
        &bind(&MagicAngle::SPEC, opts, MagicAngle::read)?,
        io,
    )
}

pub(super) fn run_with(dev: &Dev, ctx: &Ctx, o: &MagicAngle, io: Io) -> Result<Outcome> {
    let (draw, sc) = magic_setup(o, ctx)?;
    let [b, _, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ws = ws(dev.shape);
    ph.check(&ws)?;
    let (md, n) = (ph.at(ws.field), b * h * w);
    let Some(Scalars {
        te,
        t2_base,
        d_t2,
        base,
        cf,
        rs,
        area,
    }) = sc
    else {
        // `Done` with no change: a complex input copied, a real one's magnitude (as `|x 1|`).
        if !io.real {
            return Ok(Outcome::Identity);
        }
        dev.l.zero(md, 4 * n)?;
        affine(&ph, md, n, 0.0, 1.0, 0.0)?;
        ph.mul(io, md, dev.shape[1], true)?;
        return Ok(Outcome::Written);
    };
    let mask = foreground(ctx)?;
    let mut t = Tables::new();
    let mut axes = linspace_f32(-1.0, 1.0, h);
    axes.extend(linspace_f32(-1.0, 1.0, w));
    let ax = t.push(&axes);
    let un = t.draws(&draw, b)?;
    let base_at = t.upload(&ph, &ws)?;
    let at = |o: usize| base_at + 4 * o as u64;
    let (sup, cdf) = (ph.at(ws.mag), ph.at(ws.field2));
    let (pts, cnt) = (ph.at(ws.aux), ph.at(ws.aux + 16 * b * SLOTS));
    let npatch = cnt + 4 * b as u64;
    let mk = match &mask {
        Some(m) => {
            dev.l.upload(md, m)?;
            md
        }
        None => 0,
    };
    ph.support(&ws, io)?;
    let hw = (h * w) as u64;
    let pk = ph.at(ws.peak());
    dev.l.zero(cnt, 4 * b)?;
    // `ws.mag` holds the coil maximum, then (in place) the support.
    let mut a = [
        Arg::P(sup),
        Arg::P(pk),
        u(b),
        Arg::L(hw),
        Arg::F(1e-8),
        Arg::P(sup),
        Arg::P(cnt),
    ];
    ph.run("mg_bits", n, &mut a)?;
    let mut a = [Arg::P(sup), Arg::P(cnt), Arg::P(mk), u(b), Arg::L(hw)];
    ph.run("mg_fill", n, &mut a)?;
    let mut a = [
        Arg::P(sup),
        Arg::L(hw),
        Arg::D(cf),
        Arg::D(area),
        Arg::P(cdf),
        Arg::P(npatch),
    ];
    ph.l.run("mg_scan", (b as u32, 1), SCAN_T, &mut a)?;
    let mut a = [
        Arg::P(cdf),
        Arg::P(at(un)),
        Arg::P(npatch),
        u(b),
        u(h),
        u(w),
        Arg::F(rs as f32),
        Arg::P(pts),
    ];
    ph.run("mg_patch", b * SLOTS, &mut a)?;
    let mut a = [
        Arg::P(sup),
        Arg::P(pts),
        Arg::P(npatch),
        Arg::P(at(un)),
        Arg::P(at(ax)),
        Arg::P(at(ax + h)),
        u(b),
        u(h),
        u(w),
        Arg::F(t2_base as f32),
        Arg::F(d_t2),
        Arg::F(te as f32),
        Arg::F(base),
        Arg::P(md),
    ];
    ph.run("mg_mod", n, &mut a)?;
    ph.mul(io, md, dev.shape[1], true)?;
    Ok(Outcome::Written)
}
