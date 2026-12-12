//! D17 `susceptibility` on the device: the host's checks and draw (`dipole::susceptibility_setup`),
//! torch's bicubic upsampling of the normals (`sc_chi`, bitwise), the dipole field
//! `Re ifft2c(fft2c(χ) D)` through the stage's k-space multiplier on a one-coil view of the call,
//! the exact per-sample peak of its real part, and one pass applying phase and dropout. A real
//! input is the lifted op's magnitude. Extra workspace: the field (`8 B H W`), the tap tables,
//! the normals and the peaks.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::dipole::{SusSetup, Susceptibility, dipole, susceptibility_setup};
use crate::degrade::kplan::{Domain, Factors, KPlan};
use crate::degrade::kspace::Per;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::interp::bicubic::{Taps, axis_taps};

use super::super::kplan;
use super::{Dev, Io, Opts, Outcome, Ph, u};

/// `(field, taps, normals, peak, total)` offsets in the extra region.
fn regions([b, _, h, w]: [usize; 4]) -> [usize; 5] {
    let (hl, wl) = (h / 16 + 1, w / 16 + 1);
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    let r = [
        take(8 * b * h * w),
        take(32 * (h + w)),
        take(4 * b * hl * wl),
        take(4 * b),
    ];
    [r[0], r[1], r[2], r[3], at]
}

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(regions(call.shape)[4])
}

pub(super) fn flat(t: &[Taps]) -> impl Iterator<Item = f32> + '_ {
    t.iter().flat_map(|q| {
        q.map(|(i, _)| i as f32)
            .into_iter()
            .chain(q.map(|(_, w)| w))
    })
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: Io) -> Result<Outcome> {
    let o = bind(&Susceptibility::SPEC, opts, Susceptibility::read)?;
    let SusSetup {
        z,
        low: (hl, wl),
        along_y,
        axial,
        c_phase,
        c_drop,
    } = susceptibility_setup(&o, ctx)?;
    let [b, c, h, w] = dev.shape;
    let [fo, to, zo, po, bytes] = regions(dev.shape);
    if dev.lay.extra_bytes < bytes {
        return Err(Error::Value(format!(
            "susceptibility workspace region of {} bytes, the call needs {bytes}",
            dev.lay.extra_bytes
        )));
    }
    let ph = Ph::new(dev)?;
    let (k, taps, zl, peak) = (ph.at(fo), ph.at(to), ph.at(zo), ph.at(po));
    let t: Vec<f32> = flat(&axis_taps(hl, h, false))
        .chain(flat(&axis_taps(wl, w, false)))
        .collect();
    dev.l.upload(taps, &t)?;
    let mut normals = Vec::with_capacity(b * hl * wl);
    for s in 0..b {
        normals.extend(z.sample(s)?);
    }
    dev.l.upload(zl, &normals)?;
    let mut a = [
        Arg::P(zl),
        Arg::P(taps),
        u(b),
        u(hl),
        u(wl),
        u(h),
        u(w),
        Arg::P(k),
    ];
    ph.run("sc_chi", b * h * w, &mut a)?;
    // The field on a one-coil view of the call: the multiplier runs per (sample, coil) plane.
    let one = Dev {
        l: Launch::new(&super::super::MODULE, dev.ordinal, dev.l.stream())?,
        ordinal: dev.ordinal,
        shape: [b, 1, h, w],
        ws: dev.ws,
        lay: dev.lay,
        status: dev.status,
    };
    let kernel = dipole(h, w, along_y, axial);
    let plan = KPlan::Mul(Factors::Real(kernel), Per::Point, Domain::Always);
    kplan::run(&one, plan, (k, k))?;
    dev.l.zero(peak, 4 * b)?;
    let hw = (h * w) as u64;
    let mut a = [Arg::P(k), Arg::L(hw), Arg::L(b as u64 * hw), Arg::P(peak)];
    ph.run("sc_peak", b * h * w, &mut a)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(io.x),
        Arg::P(io.out),
        Arg::U(io.real.into()),
        Arg::P(k),
        Arg::P(peak),
        u(c),
        Arg::L(hw),
        Arg::L(n as u64),
        Arg::F(c_phase),
        Arg::F(c_drop),
    ];
    ph.run("sc_apply", n, &mut a)?;
    Ok(Outcome::Written)
}
