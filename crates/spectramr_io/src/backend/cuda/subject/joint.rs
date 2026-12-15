//! The body of `JointKSpaceImageRotation` (`transforms::device::joint`): the element and axis
//! tables uploaded, one sampling launch per included image.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::joint::PARAMS;
use crate::transforms::device::{Call, Plan, batch};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.params.is_empty() {
        return Ok(());
    }
    let b = batch(call)?;
    dev.l.upload(dev.at(0), &p.tables)?;
    let (cs, sh) = (dev.at(0), dev.at(8 * b));
    for (i, job) in p.params.as_chunks::<PARAMS>().0.iter().enumerate() {
        let v: Vec<usize> = job.iter().map(|&x| x as usize).collect();
        let [code, read, planes, c, h, w, d, at] = v[..] else {
            unreachable!()
        };
        let comps = if code >= 2 { 2 } else { 1 };
        let n = planes * h * w * d * comps;
        let mut a = [
            Arg::P(bufs.inputs[read]),
            Arg::P(bufs.outputs[i]),
            Arg::P(cs),
            Arg::P(sh),
            Arg::P(dev.at(at)),
            u(c),
            u(h),
            u(w),
            u(d),
            u(comps),
            Arg::L(n as u64),
        ];
        dev.run(
            &format!("jr_rot_{}", ["f4", "f8", "c8", "c16"][code]),
            n,
            &mut a,
        )?;
    }
    Ok(())
}
