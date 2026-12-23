//! The body of `PhysicsInformedMasking` (`transforms::device::physics_mask`): one launch writes
//! the masked pair, the unmasked copy, the label map and the realised acceleration from the
//! bit-packed mask; a complex `target` is re-interleaved by a second. The `equispaced` pattern
//! first flags each item's acquired lines and settles its window (`u32` per item and line beside
//! the mask in the workspace).

use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::physics_mask::{COPY, INTERLEAVE};
use crate::transforms::device::{Call, Plan, input};

/// The plan of an `equispaced` call: the lines of an item and the bins between two of them.
struct Window {
    rows: bool,
    lines: usize,
    bins_per_line: usize,
    flag_bytes: usize,
}

fn window(p: &Plan, call: &Call) -> Result<Option<Window>> {
    let (Some(key), Some(&on)) = (p.reads.first(), p.params.get(2)) else {
        return Ok(None);
    };
    if on == 0.0 {
        return Ok(None);
    }
    let sh = &input(call, key)?.shape;
    let rows = p.params[3] != 0.0;
    let (lines, bins_per_line) = if rows { (sh[2], sh[3]) } else { (sh[3], 1) };
    Ok(Some(Window {
        rows,
        lines,
        bins_per_line,
        flag_bytes: aligned(4 * sh[0] * lines),
    }))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let flags = window(p, call)?.map_or(0, |w| w.flag_bytes);
    Ok(aligned(p.tables.len()) + flags)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let Some(key) = p.reads.first() else {
        return Ok(());
    };
    let x = input(call, key)?;
    let (b, d) = (x.shape[0], x.shape[4]);
    let block = x.shape[2] * x.shape[3] * d;
    let mask = dev.at(0);
    dev.l.upload(mask, &p.tables)?;
    let o = bufs.outputs;
    let mode = p.params[1] as u8;
    let (copy, label) = match mode {
        COPY => (o[3], o[4]),
        INTERLEAVE => (0, o[4]),
        _ => (0, o[3]),
    };
    let (pairs, cells) = (b * x.shape[1] / 2 * block, b * block);
    let f64 = x.dtype == DType::F64;
    if let Some(w) = window(p, call)? {
        let on = dev.at(aligned(p.tables.len()));
        dev.l.zero(on, w.flag_bytes)?;
        let geometry = [
            Arg::L(block.max(1) as u64),
            Arg::L(d.max(1) as u64),
            Arg::L((x.shape[1] / 2).max(1) as u64),
            Arg::L(w.lines as u64),
            Arg::L(x.shape[3].max(1) as u64),
            u(usize::from(w.rows)),
        ];
        let mut a = vec![Arg::P(bufs.inputs[0]), Arg::P(on)];
        a.extend(geometry);
        a.push(Arg::L(pairs as u64));
        let name = if f64 { "pm_lines_f8" } else { "pm_lines_f4" };
        dev.run(name, pairs, &mut a)?;
        let mut a = [
            Arg::P(on),
            Arg::P(mask),
            Arg::P(o[0]),
            Arg::P(bufs.status),
            Arg::L(w.lines as u64),
            Arg::L(w.bins_per_line as u64),
            u(p.params[4] as usize),
            u(p.params[5] as usize),
            u(b),
        ];
        dev.run("pm_window", b, &mut a)?;
        let mut a = [bufs.inputs[0], o[1], o[2], copy, label, on, mask]
            .map(Arg::P)
            .to_vec();
        a.extend(geometry);
        a.extend([Arg::L(cells as u64), Arg::L(pairs as u64)]);
        let name = if f64 { "pm_within_f8" } else { "pm_within_f4" };
        dev.run(name, pairs.max(cells), &mut a)?;
        return split_target(dev, call, bufs, mode);
    }
    let name = if f64 { "pm_apply_f8" } else { "pm_apply_f4" };
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(o[1]),
        Arg::P(o[2]),
        Arg::P(copy),
        Arg::P(label),
        Arg::P(o[0]),
        Arg::P(mask),
        Arg::F(p.params[0] as f32),
        Arg::L(block.max(1) as u64),
        Arg::L(d.max(1) as u64),
        Arg::L(b as u64),
        Arg::L(cells as u64),
        Arg::L(pairs as u64),
    ];
    dev.run(name, pairs.max(cells).max(b), &mut a)?;
    split_target(dev, call, bufs, mode)
}

/// A complex `target` as Re/Im-interleaved channels.
fn split_target(dev: &Dev, call: &Call, bufs: &Buffers, mode: u8) -> Result<()> {
    if mode == INTERLEAVE {
        let t = input(call, "target")?;
        let per: usize = t.shape[2..].iter().product();
        let n = t.shape[0] * t.shape[1] * per;
        let name = if t.dtype == DType::C128 {
            "pm_split_c16"
        } else {
            "pm_split_c8"
        };
        let mut a = [
            Arg::P(bufs.inputs[1]),
            Arg::P(bufs.outputs[3]),
            Arg::L(per.max(1) as u64),
            Arg::L(n as u64),
        ];
        if n > 0 {
            dev.run(name, n, &mut a)?;
        }
    }
    Ok(())
}
