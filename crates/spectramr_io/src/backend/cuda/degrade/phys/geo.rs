//! D10b `b0_geometric_distortion` on the device: the host's checks and draws
//! (`geometric::b0_geometric_setup`); the polynomial field (bitwise), centred on its float64 mean
//! (a fixed tree here, a serial sum on the host: an ulp of the mean at most), the bicubic noise
//! part (`sc_chi`, bitwise), their exact peaks, and one pass sampling the input on the
//! pulled-back grid (torch's bilinear `grid_sample`, border, align_corners, bitwise given the
//! grid). A real input gives `|value|`, as the lifted gather. Extra workspace: the two fields
//! (`8 B H W` each), the taps, the draws and the peaks.

use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::geometric::{B0Geometric, b0_geometric_setup};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::interp::bicubic::axis_taps;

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

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: i32) -> Result<usize> {
    Ok(regions(call.shape)[6])
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&B0Geometric::SPEC, opts, B0Geometric::read)?;
    let (z, pk, (sx, sy), (gx, gy)) = b0_geometric_setup(&o, ctx)?;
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
    Ok(Outcome::Written)
}
