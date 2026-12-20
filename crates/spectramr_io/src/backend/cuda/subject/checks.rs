//! The bodies of `transforms::device::checks`: the extent status of
//! `RefuseSpatialAugmentationOfPaddedSlice` and the two passes of `PhaseResidualTransform`
//! (the float64 phasors in the workspace, then the residual).

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch, input};

pub(super) fn extent_bytes(_: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(0)
}

pub(super) fn extent_run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let g = |i: usize| Arg::L(p.params[i] as i64 as u64);
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.status),
        u(b),
        g(0),
        g(1),
        g(2),
    ];
    dev.run("hd_extent", b, &mut a)
}

/// The largest key's phasor table: 32 bytes per output voxel.
pub(super) fn phase_bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    let most = p
        .outputs
        .iter()
        .map(|o| o.shape.iter().product::<usize>())
        .max()
        .unwrap_or(0);
    Ok(aligned(32 * most))
}

pub(super) fn phase_run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    for (j, key) in p.reads.iter().enumerate() {
        let t = input(call, key)?;
        let o = &p.outputs[j];
        let (pairs, k) = (p.params[2 * j] as u32, p.params[2 * j + 1] as usize);
        let (cc, nx, ny) = (o.shape[1], o.shape[2], o.shape[3]);
        let nz = o.shape.get(4).copied().unwrap_or(1);
        let n: usize = o.shape.iter().product();
        if n == 0 {
            continue;
        }
        let cplx = u32::from(t.dtype.is_complex());
        let s = if matches!(t.dtype, DType::F32 | DType::C64) {
            "f"
        } else {
            "d"
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(dev.ws),
            Arg::L(n as u64),
            u(cc),
            Arg::L((nx * ny * nz) as u64),
            Arg::U(pairs),
            Arg::U(cplx),
        ];
        dev.run(&format!("pr_unit_{s}"), n, &mut a)?;
        let r = if o.dtype == DType::F32 { "f" } else { "d" };
        let mut a = [
            Arg::P(dev.ws),
            Arg::P(bufs.outputs[j]),
            Arg::L(n as u64),
            u(nx),
            u(ny),
            u(nz),
            u(k / 2),
        ];
        dev.run(&format!("pr_res_{r}"), n, &mut a)?;
    }
    Ok(())
}
