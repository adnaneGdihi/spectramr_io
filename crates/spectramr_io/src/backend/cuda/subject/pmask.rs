//! The body of `PhysicsInformedMasking` (`transforms::device::physics_mask`): the masked pair
//! (and the unmasked copy) in one launch, the label map and realised acceleration in a second,
//! and a complex `target` re-interleaved in a third.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::physics_mask::{COPY, INTERLEAVE};
use crate::transforms::device::{Call, Plan, input};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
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
    let pairs = b * x.shape[1] / 2 * block;
    if pairs > 0 {
        let name = if x.dtype == DType::F64 {
            "pm_apply_f8"
        } else {
            "pm_apply_f4"
        };
        let mut a = [
            Arg::P(bufs.inputs[0]),
            Arg::P(o[1]),
            Arg::P(o[2]),
            Arg::P(copy),
            Arg::P(mask),
            Arg::L(block as u64),
            Arg::L(d as u64),
            Arg::L(pairs as u64),
        ];
        dev.run(name, pairs, &mut a)?;
    }
    let cells = b * block;
    let mut a = [
        Arg::P(label),
        Arg::P(o[0]),
        Arg::P(mask),
        Arg::F(p.params[0] as f32),
        Arg::L(block.max(1) as u64),
        Arg::L(d.max(1) as u64),
        Arg::L(b as u64),
        Arg::L(cells as u64),
    ];
    dev.run("pm_label", cells.max(b), &mut a)?;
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
            Arg::P(o[3]),
            Arg::L(per.max(1) as u64),
            Arg::L(n as u64),
        ];
        if n > 0 {
            dev.run(name, n, &mut a)?;
        }
    }
    Ok(())
}
