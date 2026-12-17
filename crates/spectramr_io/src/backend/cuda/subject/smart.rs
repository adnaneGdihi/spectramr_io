//! The body of `SmartGeometricStandardization` (`transforms::device::smart`): the index and tap
//! tables uploaded, one launch per resized key.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::smart::PARAMS;
use crate::transforms::device::{Call, Plan};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, _: &Call, bufs: &Buffers) -> Result<()> {
    if p.tables.is_empty() {
        return Ok(());
    }
    dev.l.upload(dev.at(0), &p.tables)?;
    for job in p.params.as_chunks::<PARAMS>().0 {
        let v: Vec<usize> = job.iter().map(|&x| x as usize).collect();
        let [mode, read, out, code, planes, h, w, d, th, tw, small, at] = v[..] else {
            unreachable!()
        };
        let n = planes * th * tw * d;
        let (x, y, t) = (bufs.inputs[read], bufs.outputs[out], dev.at(at));
        if mode == 0 {
            let my = t;
            let mx = t + 4 * th as u64;
            let mut a = [
                Arg::P(x),
                Arg::P(y),
                Arg::P(my),
                Arg::P(mx),
                u(h),
                u(w),
                u(d),
                u(th),
                u(tw),
                Arg::L(n as u64),
            ];
            dev.run(&format!("sg_gather_{code}"), n, &mut a)?;
        } else {
            let comps = if code >= 2 { 2 } else { 1 };
            let name = if code % 2 == 0 {
                "sg_bil_f"
            } else {
                "sg_bil_d"
            };
            let m = n * comps;
            let mut a = [
                Arg::P(x),
                Arg::P(y),
                Arg::P(t),
                u(h),
                u(w),
                u(d),
                u(th),
                u(tw),
                u(small),
                u(comps),
                Arg::L(m as u64),
            ];
            dev.run(name, m, &mut a)?;
        }
    }
    Ok(())
}
