//! The body of `KeptMeasurementCheck` (`transforms::device::kept`): one status per item.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch, input};

pub(super) fn bytes(_: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(8 * batch(call)?))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let m = input(call, "mask")?;
    let tag = match m.dtype {
        DType::F32 => "f4",
        DType::F64 => "f8",
        DType::U8 => "u1",
        DType::I16 => "i2",
        DType::U16 => "u2",
        DType::I32 => "i4",
        DType::I64 => "i8",
        DType::C64 => "c8",
        DType::C128 => "c16",
        // Described only when no item's window reads the mask.
        _ => "none",
    };
    if tag == "none" {
        let mut a = [Arg::P(bufs.status), Arg::U(b as u32)];
        return dev.run("km_pass", b, &mut a);
    }
    let acs = dev.at(0);
    dev.l.upload(acs, &p.tables)?;
    let (c, h, w) = (m.shape[1], m.shape[2], m.shape[3]);
    let d: usize = m.shape[4..].iter().product();
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::U(c as u32),
        Arg::U(h as u32),
        Arg::U(w as u32),
        Arg::U(d as u32),
        Arg::P(acs),
        Arg::P(bufs.status),
        Arg::P(bufs.aux(b)),
    ];
    dev.l
        .run(&format!("km_window_{tag}"), (b as u32, 1), 256, &mut a)
}
