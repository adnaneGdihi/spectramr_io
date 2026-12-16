//! The body of `SliceProfileTransform` (`transforms::device::slice_profile`): one launch per key,
//! each thread one output voxel (the host's float64 tap loop at its decimated source plane).
//! Workspace: the uploaded taps and flags.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, input};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let tab = dev.at(0);
    sim.0.upload(tab, &p.tables)?;
    let (kl, s1, axis) = (
        p.params[0] as usize,
        p.params[1] as usize,
        p.params[2] as usize,
    );
    let b = call.items.len();
    let flags = tab + (8 * kl * b) as u64;
    for (j, key) in p.reads.iter().enumerate() {
        let x = input(call, key)?;
        let total: usize = x.shape.iter().product();
        let st: usize = x.shape[axis + 1..].iter().product();
        let kernel = if x.dtype == DType::F64 {
            "sp_corr_f8"
        } else {
            "sp_corr_f4"
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(tab),
            Arg::P(flags),
            u(kl),
            u(s1),
            u(x.shape[axis]),
            Arg::L(st as u64),
            Arg::L((total / b.max(1)) as u64),
            Arg::L(total as u64),
        ];
        sim.run(kernel, total, &mut a)?;
    }
    Ok(())
}
