//! The body of `NoiseGateTransform` (`transforms::device::noise_gate`).

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch, input};

use crate::backend::cuda::runtime::common::BLOCK;

pub(super) fn bytes(_: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let b = batch(call)?;
    Ok(aligned(16 * b) + aligned(1024 * b))
}

fn tag(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "f4",
        DType::F64 => "f8",
        DType::U8 => "u1",
        DType::I8 => "i1",
        DType::I16 => "i2",
        DType::U16 => "u2",
        DType::I32 => "i4",
        DType::U32 => "u4",
        DType::I64 => "i8",
        DType::U64 => "u8",
        d => return Err(Error::Type(format!("NoiseGateTransform of {d:?}"))),
    })
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let (state, hist) = (dev.at(0), dev.at(aligned(16 * b)));
    let value = p.params[p.reads.len()];
    for (j, key) in p.reads.iter().enumerate() {
        let t = input(call, key)?;
        let per: usize = t.shape[1..].iter().product();
        if per == 0 {
            continue;
        }
        let name = tag(t.dtype)?;
        let bits = if t.dtype == DType::F64 { 64u32 } else { 32 };
        let mut a = [
            Arg::P(state),
            Arg::P(hist),
            u(b),
            Arg::L(p.params[j] as u64),
        ];
        dev.run("ng_init", 256 * b, &mut a)?;
        let blocks = per.div_ceil(BLOCK as usize * 8).clamp(1, 120) as u32;
        for shift in (0..bits).step_by(8).rev() {
            let mut a = [
                Arg::P(bufs.inputs[j]),
                Arg::L(per as u64),
                Arg::U(shift),
                Arg::U(bits),
                Arg::P(state),
                Arg::P(hist),
            ];
            dev.l.run(
                &format!("ng_hist_{name}"),
                (blocks, b as u32),
                BLOCK,
                &mut a,
            )?;
            let mut a = [Arg::P(state), Arg::P(hist), u(b), Arg::U(shift)];
            dev.run("ng_pick", b, &mut a)?;
        }
        let total = per * b;
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::L(per as u64),
            Arg::L(total as u64),
            Arg::P(state),
            Arg::D(value),
        ];
        dev.run(&format!("ng_gate_{name}"), total, &mut a)?;
    }
    Ok(())
}
