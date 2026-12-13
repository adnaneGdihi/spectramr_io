//! The body of `RetrospectiveImageUndersampling` (`transforms::device::undersample`). Workspace:
//! the mask table, the `(P D, H, W)` complex planes and the cuFFT work area.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u as sz;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan};

struct Dims {
    h: usize,
    w: usize,
    d: usize,
    planes: usize,
    double: bool,
}

fn dims(p: &Plan) -> Dims {
    Dims {
        h: p.params[0] as usize,
        w: p.params[1] as usize,
        d: p.params[2] as usize,
        planes: p.params[3] as usize,
        double: p.params[4] != 0.0,
    }
}

/// `(planes offset, fft work offset, total, fft work bytes)` on `ordinal`.
fn layout(p: &Plan, ordinal: i32) -> Result<(usize, usize, usize, usize)> {
    let g = dims(p);
    let n = g.planes * g.d;
    let z = if g.double { 16 } else { 8 };
    let pr = if g.double {
        Precision::C128
    } else {
        Precision::C64
    };
    let work = plan::work_bytes_at(ordinal, &[g.h, g.w], n, pr)?;
    let tab = aligned(p.tables.len());
    let planes = aligned(n * g.h * g.w * z);
    Ok((tab, tab + planes, tab + planes + aligned(work), work))
}

pub(super) fn bytes(p: &Plan, _call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    Ok(layout(p, ctx.ordinal)?.2)
}

pub(super) fn run(dev: &Dev, p: &Plan, _call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let g = dims(p);
    let (zo, fo, _, work) = layout(p, dev.ordinal)?;
    let (tab, z, fft) = (dev.at(0), dev.at(zo), (dev.at(fo), work));
    dev.l.upload(tab, &p.tables)?;
    let n = g.planes * g.d;
    let (tag, zt, pr) = if g.double {
        ("f8", "c16", Precision::C128)
    } else {
        ("f4", "c8", Precision::C64)
    };
    let real = |v: f64| {
        if g.double {
            Arg::D(v)
        } else {
            Arg::F(v as f32)
        }
    };
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(z),
        Arg::L(g.planes as u64),
        sz(g.h),
        sz(g.w),
        sz(g.d),
    ];
    dev.run(&format!("tr_pack_{tag}"), n * g.h * g.w, &mut a)?;
    plan::fftn_of(
        &dev.l,
        dev.ordinal,
        &[g.h, g.w],
        n,
        (z, z),
        fft,
        (false, pr),
    )?;
    let s = 1.0 / ((g.h * g.w) as f64).sqrt();
    let mut a = [
        Arg::P(z),
        Arg::P(tab),
        Arg::L(n as u64),
        sz(g.h),
        sz(g.w),
        real(s),
    ];
    dev.run(&format!("us_mask_{zt}"), n * g.h * g.w, &mut a)?;
    plan::fftn_of(&dev.l, dev.ordinal, &[g.h, g.w], n, (z, z), fft, (true, pr))?;
    let mut a = [
        Arg::P(z),
        Arg::P(bufs.outputs[0]),
        Arg::L(g.planes as u64),
        sz(g.h),
        sz(g.w),
        sz(g.d),
        real(s),
    ];
    dev.run(&format!("us_mag_{zt}"), n * g.h * g.w, &mut a)
}
