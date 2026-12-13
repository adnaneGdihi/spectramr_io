//! `ComplementaryRepMasking`'s device body (`rep.cu`): column support, one draw thread per
//! (item, slice) at the host's Philox counters, the per-item mean achieved R, the masked image(s)
//! and the three masks. Workspace: the stream-key table, the support flags, `M1`/`M2` bytes,
//! the draw scratch (3 W `u32` per slot), the achieved R and the per-slot status.

use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};

/// `(kind, element size)` of `rep.cu`.
fn kind(t: DType) -> Result<(usize, usize)> {
    Ok(match t {
        DType::C64 => (2, 4),
        DType::C128 => (2, 8),
        DType::F32 => (1, 4),
        DType::F64 => (1, 8),
        DType::F16 => (3, 2),
        DType::BF16 => (4, 2),
        DType::Bool => return Err(Error::Type("a bool image is not k-space".into())),
        t => (0, t.size()),
    })
}

/// Byte offsets: keys, flags, m1, m2, scratch, achieved, slot status; and the total.
fn layout(p: &Plan, call: &Call) -> Result<([usize; 7], usize, [usize; 5])> {
    let x = device::input(call, "input")?;
    let d = device::image5(call.name, "input", x)?;
    let [b, _, _, w, s] = d;
    let slots = b * s;
    let sizes = [
        p.tables.len(),
        4 * slots * w,
        slots * w,
        slots * w,
        12 * slots * w,
        8 * slots,
        4 * slots,
    ];
    let mut off = [0usize; 7];
    let mut at = 0;
    for (o, n) in off.iter_mut().zip(sizes) {
        *o = at;
        at += aligned(n);
    }
    Ok((off, at, d))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(layout(p, call)?.1)
}

/// `out = x * M1` (and `meas`, the copy, when non-zero) for the image at `key`.
fn apply_mask(dev: &Dev, call: &Call, key: &str, io: (u64, u64, u64), m1: u64) -> Result<()> {
    let x = device::input(call, key)?;
    let [b, c, h, w, s] = device::image5(call.name, key, x)?;
    let (k, es) = kind(x.dtype)?;
    let n = b * c * h * w * s;
    let mut a = [
        Arg::P(io.0),
        Arg::P(io.1),
        Arg::P(io.2),
        Arg::P(m1),
        Arg::L(n as u64),
        u(k),
        u(es),
        u(h),
        u(w),
        u(s),
        u(c),
    ];
    dev.run("rp_apply", n, &mut a)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let (off, _, [b, c, h, w, s]) = layout(p, call)?;
    let at = |i: usize| dev.at(off[i]);
    let (keys, flags, m1, m2, scratch, ach, sst) =
        (at(0), at(1), at(2), at(3), at(4), at(5), at(6));
    dev.l.upload(keys, &p.tables)?;
    dev.l.zero(flags, 4 * b * s * w)?;
    let x = bufs.inputs[0];
    let (k, es) = kind(device::input(call, "input")?.dtype)?;
    let n = b * c * h * w * s;
    let mut a = [
        Arg::P(x),
        Arg::P(flags),
        Arg::L(n as u64),
        u(k),
        u(es),
        u(h),
        u(w),
        u(s),
        u(c),
    ];
    dev.run("rp_support", n, &mut a)?;
    let [r, mode, lo, hi] = [p.params[0], p.params[1], p.params[2], p.params[3]];
    let mut a = [
        Arg::P(flags),
        Arg::P(keys),
        Arg::P(m1),
        Arg::P(m2),
        Arg::P(ach),
        Arg::P(sst),
        Arg::P(scratch),
        u(b),
        u(s),
        u(w),
        Arg::D(r),
        u(mode as usize),
        u(lo as usize),
        u(hi as usize),
    ];
    dev.run("rp_draw", b * s, &mut a)?;
    let o = bufs.outputs;
    let mut a = [
        Arg::P(ach),
        Arg::P(sst),
        Arg::P(o[0]),
        Arg::P(bufs.status),
        u(b),
        u(s),
    ];
    dev.run("rp_mean", b, &mut a)?;
    // outputs: realised_acceleration, input, [input_alt], mask, measured_kspace, loss, support
    let alt = usize::from(p.reads.len() == 2);
    apply_mask(dev, call, "input", (x, o[1], o[3 + alt]), m1)?;
    if alt == 1 {
        apply_mask(dev, call, "input_alt", (bufs.inputs[1], o[2], 0), m1)?;
    }
    let nm = b * h * w * s;
    let mut a = [
        Arg::P(m1),
        Arg::P(m2),
        Arg::P(flags),
        Arg::P(o[2 + alt]),
        Arg::P(o[4 + alt]),
        Arg::P(o[5 + alt]),
        Arg::L(nm as u64),
        u(h),
        u(w),
        u(s),
    ];
    dev.run("rp_masks", nm, &mut a)
}
