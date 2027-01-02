//! The warps on the device: `geometric_warp`, `gradient_nonlinearity` (below) and D10b
//! `b0_geometric_distortion`: the host's checks and draws
//! (`geometric::b0_geometric_setup`); the polynomial field (bitwise), centred on its float64 mean
//! (a fixed tree here, a serial sum on the host: an ulp of the mean at most), the bicubic noise
//! part (`sc_chi`, bitwise), their exact peaks, and one pass sampling the input on the
//! pulled-back grid (torch's bilinear `grid_sample`, border, align_corners, bitwise given the
//! grid). A real input gives `|value|`, as the lifted gather. Extra workspace: the two fields
//! (`8 B H W` each), the taps, the draws and the peaks.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::geometric::{B0Geometric, b0_geometric_setup};
use crate::degrade::geowarp::{
    GeometricWarp, GradientNonlinearity, gnl_coefficients, warp_modes, warp_setup,
};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::interp::bicubic::axis_taps;

use super::b0::lifted_identity;
use super::sus::flat;
use super::{Dev, Io, Opts, Outcome, Ph, u};

fn low(h: usize, w: usize) -> (usize, usize) {
    ((h / 16).max(2), (w / 16).max(2))
}

/// `(f, noise, taps, coef, normals, peaks, total)` offsets in the extra region.
fn regions([b, _, h, w]: [usize; 4]) -> [usize; 7] {
    let (hl, wl) = low(h, w);
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    let n = 8 * b * h * w;
    let r = [
        take(n),
        take(n),
        take(32 * (h + w)),
        take(24 * b),
        take(4 * b * hl * wl),
        take(8 * b),
    ];
    [r[0], r[1], r[2], r[3], r[4], r[5], at]
}

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(regions(call.shape)[6])
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    run_with(
        dev,
        ctx,
        &bind(&B0Geometric::SPEC, opts, B0Geometric::read)?,
        io,
    )
}

pub(super) fn run_with(dev: &Dev, ctx: &Ctx, o: &B0Geometric, io: Io) -> Result<Outcome> {
    run_keeping(dev, ctx, o, io, None)
}

/// [`run_with`], also writing the applied field and PE shift (`float32 (B, H, W)` each) to
/// `keep` when given.
pub(super) fn run_keeping(
    dev: &Dev,
    ctx: &Ctx,
    o: &B0Geometric,
    io: Io,
    keep: Option<(u64, u64)>,
) -> Result<Outcome> {
    let (z, pk, (sx, sy), (gx, gy)) = b0_geometric_setup(o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let (hl, wl) = low(h, w);
    let [fo, no, to, co, zo, po, bytes] = regions(dev.shape);
    if dev.lay.extra_bytes < bytes {
        return Err(Error::Value(format!(
            "b0_geometric_distortion workspace region of {} bytes, the call needs {bytes}",
            dev.lay.extra_bytes
        )));
    }
    let ph = Ph::new(dev)?;
    let at = |o: usize| ph.at(o);
    let (mut coef, mut normals) = (Vec::with_capacity(6 * b), Vec::with_capacity(b * hl * wl));
    for s in 0..b {
        let r = z.sample(s)?;
        coef.extend_from_slice(&r[..6]);
        normals.extend_from_slice(&r[6..]);
    }
    let t: Vec<f32> = flat(&axis_taps(hl, h, false))
        .chain(flat(&axis_taps(wl, w, false)))
        .collect();
    dev.l.upload(at(to), &t)?;
    dev.l.upload(at(co), &coef)?;
    dev.l.upload(at(zo), &normals)?;
    let (f, nz, pa, pb) = (at(fo), at(no), at(po), at(po) + 4 * b as u64);
    let m = b * h * w;
    let hw = (h * w) as u64;
    ph.run(
        "bg_poly",
        m,
        &mut [Arg::P(at(co)), u(b), u(h), u(w), Arg::P(f)],
    )?;
    ph.l.run(
        "bg_center",
        (b as u32, 1),
        256,
        &mut [Arg::P(f), Arg::L(hw)],
    )?;
    let mut a = [
        Arg::P(at(zo)),
        Arg::P(at(to)),
        u(b),
        u(hl),
        u(wl),
        u(h),
        u(w),
        Arg::P(nz),
    ];
    ph.run("sc_chi", m, &mut a)?;
    dev.l.zero(pa, 8 * b)?;
    for (src, pk) in [(f, pa), (nz, pb)] {
        let mut a = [Arg::P(src), Arg::L(hw), Arg::L(m as u64), Arg::P(pk)];
        ph.run("sc_peak", m, &mut a)?;
    }
    let n = dev.elems();
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(f),
        Arg::P(nz),
        Arg::P(pa),
        Arg::P(pb),
        u(c),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(pk),
        Arg::F(sx),
        Arg::F(sy),
        Arg::F(gx),
        Arg::F(gy),
    ];
    ph.run("bg_apply", n, &mut a)?;
    if let Some((hz, pe)) = keep {
        let mut a = [
            Arg::P(f),
            Arg::P(nz),
            Arg::P(pa),
            Arg::P(pb),
            u(h),
            u(w),
            Arg::L(m as u64),
            Arg::F(pk),
            Arg::F(sy),
            Arg::P(hz),
            Arg::P(pe),
        ];
        ph.run("bg_field", m, &mut a)?;
    }
    Ok(Outcome::Written)
}

/// geometric_warp: one displacement field per call (`gw_disp`, `sin`/`cos` through fdlibm in float64), its
/// exact peak, then the bilinear sample of every plane.
pub(super) fn warp(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&GeometricWarp::SPEC, opts, GeometricWarp::read)?;
    let ph = Ph::new(dev)?;
    let Some((modes, r)) = warp_setup(&o, ctx)? else {
        return lifted_identity(&ph, io);
    };
    let [_, _, h, w] = dev.shape;
    let (d, pk, rt) = (ph.at(0), ph.at(8 * h * w), ph.at(8 * h * w + 256));
    dev.l.upload(rt, &r)?;
    dev.l.zero(pk, 4)?;
    let (px, py) = (
        (2.0 / (w.max(2) - 1) as f64) as f32,
        (2.0 / (h.max(2) - 1) as f64) as f32,
    );
    let mut a = [
        Arg::P(rt),
        u(modes),
        u(h),
        u(w),
        Arg::F(px),
        Arg::F(py),
        Arg::P(d),
        Arg::P(pk),
    ];
    ph.run("gw_disp", h * w, &mut a)?;
    let n = dev.elems();
    let ta = (ctx.theta * o.max_amplitude_px) as f32;
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(d),
        Arg::P(pk),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(ta),
    ];
    ph.run("gw_apply", n, &mut a)?;
    Ok(Outcome::Written)
}

pub(super) fn warp_extra(call: &Call, opts: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    let o = bind(&GeometricWarp::SPEC, opts, GeometricWarp::read)?;
    let modes = warp_modes(&o, 0)?;
    Ok(8 * call.shape[2] * call.shape[3] + 256 + 12 * modes)
}

/// gradient_nonlinearity: the polynomial grid per element (float64 sums, bitwise), sampled.
pub(super) fn gnl(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(
        &GradientNonlinearity::SPEC,
        opts,
        GradientNonlinearity::read,
    )?;
    gnl_with(dev, ctx, &o, io)
}

pub(super) fn gnl_with(dev: &Dev, ctx: &Ctx, o: &GradientNonlinearity, io: Io) -> Result<Outcome> {
    let c = gnl_coefficients(o, ctx)?;
    let [_, _, h, w] = dev.shape;
    let ph = Ph::new(dev)?;
    let ct = ph.at(0);
    dev.l.upload(ct, &c)?;
    let n = dev.elems();
    let real = Arg::U(io.real.into());
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        real,
        Arg::P(ct),
        u(h),
        u(w),
        Arg::L(n as u64),
    ];
    ph.run("gn_apply", n, &mut a)?;
    Ok(Outcome::Written)
}

pub(super) fn gnl_extra(_: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(8 * 20)
}
