//! The body of `GraphEncodingTransform` (`transforms::device::graph`): the coordinate, int and
//! index tables uploaded, one gather launch.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.outputs.is_empty() {
        return Ok(());
    }
    let v: Vec<usize> = p.params.iter().map(|&x| x as usize).collect();
    let [code, c, h, w, d, keep, permuted, ints_at, perm_at] = v[..] else {
        return Err(Error::Value("malformed GraphEncoding plan".into()));
    };
    let b = batch(call)?;
    dev.l.upload(dev.at(0), &p.tables)?;
    for (i, o) in bufs.outputs[1..].iter().enumerate() {
        dev.l
            .upload(*o, &p.tables[ints_at + 8 * b * i..][..8 * b])?;
    }
    let n = b * d * keep * 5;
    let u = |x: usize| Arg::U(x as u32);
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.outputs[0]),
        Arg::P(dev.at(0)),
        Arg::P(dev.at(perm_at)),
        u(c),
        u(h),
        u(w),
        u(d),
        u(keep),
        u(permuted),
        Arg::L(n as u64),
    ];
    dev.run(&format!("ge_nodes_{code}"), n, &mut a)
}
