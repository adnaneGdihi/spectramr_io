//! The body of `RandomB0Distortion` (`transforms::device::b0_distortion`): the uploaded fields
//! and axes, then one launch per image, one thread per output voxel. Workspace: the tables.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, image5, input};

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
    let (w, h, b) = (p.params[0] as usize, p.params[1] as usize, call.items.len());
    let (lxo, lyo) = (b * h * w, b * h * w + w);
    for (j, key) in p.reads.iter().enumerate() {
        let x = input(call, key)?;
        let [_, c, _, _, d] = image5("RandomB0Distortion", key, x)?;
        let n = b * c * w * h * d;
        let kernel = if x.dtype == DType::C64 {
            "b0_warp_c8"
        } else {
            "b0_warp_f4"
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(tab),
            u(c),
            u(w),
            u(h),
            u(d),
            u(lxo),
            u(lyo),
            u(p.params[2 + j] as usize),
            Arg::L(n as u64),
        ];
        sim.run(kernel, n, &mut a)?;
    }
    Ok(())
}
