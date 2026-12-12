//! The body of `AcquiredNoisePower` (`transforms::device::noise_power`): every key's hit counts
//! over blocks of pixels into exact integer counters, then one division per (item, key).
//! Workspace: the counters `(B, K)` and the per-key coil counts and plane sizes.

use super::super::{Buffers, Dev, SizeCtx, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch, image5, input};

const SPAN: usize = 1024;

pub(in super::super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let k = p.params[0] as usize;
    Ok(aligned(batch(call)? * k * 8) + aligned(k * 4) + aligned(k * 8))
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let g = Coils::new(dev)?;
    let (b, k) = (batch(call)?, p.params[0] as usize);
    let hits = dev.at(0);
    let coils_at = dev.at(aligned(b * k * 8));
    let planes_at = dev.at(aligned(b * k * 8) + aligned(k * 4));
    let (mut coils, mut planes) = (Vec::with_capacity(k), Vec::with_capacity(k));
    g.run("np_zero", b * k, BLOCK, &mut [Arg::P(hits), u(b * k)])?;
    for (j, key) in p.reads.iter().enumerate() {
        let x = input(call, key)?;
        let [_, c, h, w, _] = image5(call.name, key, x)?;
        let name = if x.dtype == DType::C64 {
            "np_count_c8"
        } else {
            "np_count_c16"
        };
        let chunks = u32::try_from((h * w).div_ceil(SPAN).max(1)).unwrap_or(u32::MAX);
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(hits),
            u(c),
            Arg::L((h * w) as u64),
            u(k),
            u(j),
        ];
        g.l.run(name, (chunks, b as u32), BLOCK, &mut a)?;
        coils.push(c as u32);
        planes.push((h * w) as u64);
    }
    g.l.upload(coils_at, &coils)?;
    g.l.upload(planes_at, &planes)?;
    let mut a = [
        Arg::P(hits),
        Arg::P(bufs.outputs[0]),
        Arg::P(coils_at),
        Arg::P(planes_at),
        u(b),
        u(k),
    ];
    g.run("np_finish", b * k, BLOCK, &mut a)
}
