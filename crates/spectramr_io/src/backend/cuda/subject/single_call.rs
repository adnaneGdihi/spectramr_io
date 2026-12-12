//! Single-output transforms run as Subject stages: the 5-D view of the image, and the stages
//! that check their data (a status vector, and for a masked mode the batch's `<image>.mask`).

use super::{Buffers, Dev, SizeCtx, unsupported};
use crate::backend::cuda::transforms as single;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};

/// A single-output transform that checks its data: the transform's own workspace, and its
/// launch with the status vector.
pub(super) fn checked_bytes(_: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    single::plain_bytes(&single_call(call)?.call())
}

pub(super) fn checked_run(dev: &Dev, plan: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let c = single_call(call)?;
    // A masked mode's `<image>.mask` is the plan's second read (`device::masked::read`).
    let mask = if plan.reads.len() > 1 {
        bufs.inputs[1]
    } else {
        0
    };
    single::apply_status(
        &c.call(),
        (dev.ordinal, dev.l.stream()),
        (bufs.inputs[0], mask, bufs.outputs[0]),
        bufs.workspace,
        (bufs.status, (0, 0, 0)), // `launch` folds this call's status
    )
}

pub(super) fn single_plan(call: &Call) -> Result<Plan> {
    if !single::names().contains(&call.name) {
        return Err(unsupported(call.name));
    }
    let p = device::single(call)?;
    let x = device::input(call, call.image)?;
    if x.dtype != DType::F32 {
        return Err(Error::Unsupported(format!(
            "{} on the device takes a float32 image, got {}",
            call.name,
            x.dtype.name()
        )));
    }
    Ok(p)
}

/// The single-output call on the 5-D view of `image`.
pub(super) struct SingleCall<'a> {
    src: &'a Call<'a>,
    shape: [usize; 5],
}

impl SingleCall<'_> {
    pub(super) fn call(&self) -> single::Call<'_> {
        single::Call {
            name: self.src.name,
            shape: self.shape,
            items: self.src.items,
            seeds: self.src.seeds,
            image: self.src.image,
        }
    }
}

pub(super) fn single_call<'a>(call: &'a Call<'a>) -> Result<SingleCall<'a>> {
    single_plan(call)?;
    let x = device::input(call, call.image)?;
    Ok(SingleCall {
        src: call,
        shape: device::image5(call.name, call.image, x)?,
    })
}
