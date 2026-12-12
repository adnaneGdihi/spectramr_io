//! The body of `CoilSubset` / `CoilDropout` (`transforms::device::coil_keep`).

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch, input};

use crate::backend::cuda::runtime::common::BLOCK;

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

fn tag(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "f4",
        DType::F64 => "f8",
        DType::C64 => "c8",
        DType::C128 => "c16",
        d => return Err(Error::Type(format!("coil data of {d:?}"))),
    })
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let coils = p.params[0] as usize;
    let n_coil = p.params[1] as usize;
    let keep = dev.at(0);
    dev.l.upload(keep, &p.tables)?;
    let mut j = 0;
    for _ in 0..n_coil {
        let t = input(call, &p.reads[j])?;
        let per = if t.dtype.is_complex() { 1 } else { 2 };
        let post = t.shape[2..].iter().product::<usize>();
        let rows = u32::try_from(b * coils * per).ok().filter(|&r| r < 65536);
        let (Some(rows), Ok(blocks)) = (rows, u32::try_from(post.div_ceil(BLOCK as usize))) else {
            return Err(Error::Unsupported(format!(
                "{}: coil data exceeds one launch",
                call.name
            )));
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(keep),
            u(coils),
            u(per),
            u(post),
        ];
        let name = format!("ck_mask_{}", tag(t.dtype)?);
        dev.l.run(&name, (blocks.max(1), rows), BLOCK, &mut a)?;
        j += 1;
    }
    if p.params[2] >= 0.0 {
        let t = input(call, &p.reads[j])?;
        let post = t.shape[2..].iter().product::<usize>();
        let (m_in, m_out) = (bufs.inputs[j], bufs.outputs[j]);
        let blocks = u32::try_from(post.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{}: maps exceed one launch", call.name)))?;
        let mut a = [
            Arg::P(m_in),
            Arg::P(m_out),
            Arg::P(keep),
            u(coils),
            u(post),
            u(b),
        ];
        let name = format!("ck_unit_{}", tag(t.dtype)?);
        dev.l.run(&name, (blocks.max(1), b as u32), BLOCK, &mut a)?;
        j += 1;
        if p.params[3] >= 0.0 {
            let n = coils * post * b;
            if p.params[3] == 1.0 {
                let mut a = [
                    Arg::P(m_out),
                    Arg::P(bufs.outputs[j]),
                    Arg::L((n * t.dtype.size()) as u64),
                ];
                dev.run("ck_copy", n * t.dtype.size(), &mut a)?;
            } else {
                let mut a = [
                    Arg::P(m_out),
                    Arg::P(bufs.inputs[j]),
                    Arg::P(bufs.outputs[j]),
                    Arg::P(keep),
                    u(coils),
                    u(b),
                    Arg::L((coils * post) as u64),
                ];
                let abs = if t.dtype == DType::C128 {
                    "ck_abs16"
                } else {
                    "ck_abs"
                };
                dev.run(abs, n, &mut a)?;
            }
            j += 1;
        }
    }
    if p.params[4] == 1.0 {
        let t = input(call, &p.reads[j])?;
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(keep),
            u(coils),
            u(b),
        ];
        dev.run(
            &format!("ck_cov_{}", tag(t.dtype)?),
            b * coils * coils,
            &mut a,
        )?;
        j += 1;
    }
    if p.params[5] == 1.0 {
        let t = input(call, &p.reads[j])?;
        let n = t.shape.iter().product::<usize>() * t.dtype.size();
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::L(n as u64),
        ];
        dev.run("ck_copy", n, &mut a)?;
        j += 1;
    }
    dev.l.upload(bufs.outputs[j], &p.tables[..b * coils])
}
