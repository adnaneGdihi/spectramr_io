//! The body of `HardwareUnwarp` (`transforms::device::hardware_unwarp`): the uploaded blocks and
//! geometry, the per-voxel field pass (offsets into the displacement output, grid points and
//! Jacobian factors into the workspace), then the pull-back. Workspace: the tables, the grid
//! (`12 B n`) and the factors (`8 B n`).

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, image5, input};

fn regions(p: &Plan, call: &Call) -> Result<([usize; 4], [usize; 5])> {
    let x = input(call, &p.reads[0])?;
    let d = image5("HardwareUnwarp", &p.reads[0], x)?;
    let n = d[0] * d[2] * d[3] * d[4];
    let t = aligned(p.tables.len());
    let g = t + aligned(12 * n);
    Ok(([0, t, g, g + aligned(8 * n)], d))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    Ok(regions(p, call)?.0[3])
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let ([t, g, j, _], [b, c, ni, nj, nk]) = regions(p, call)?;
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let (tab, grid, jac) = (dev.at(t), dev.at(g), dev.at(j));
    sim.0.upload(tab, &p.tables)?;
    let q = |i: usize| p.params[i] as usize;
    let (nblk, top, jon, ni_, geo, nf) = (q(0), q(1), q(2), q(3), q(5), q(6));
    let ints = tab + (8 * nf) as u64;
    let exps = ints + (4 * ni_) as u64;
    let x = input(call, &p.reads[0])?;
    let wide = matches!(x.dtype, DType::F64 | DType::C128);
    let nv = b * ni * nj * nk;
    let mut a = [
        Arg::P(ints),
        Arg::P(tab),
        Arg::P(exps),
        u(nblk),
        u(top),
        u(jon),
        Arg::P(tab + (8 * geo) as u64),
        Arg::P(tab + (8 * (geo + 21 * b)) as u64),
        u(ni),
        u(nj),
        u(nk),
        Arg::P(bufs.outputs[1]),
        Arg::P(grid),
        Arg::P(jac),
        Arg::L(nv as u64),
    ];
    sim.run(if wide { "hu_field_f8" } else { "hu_field_f4" }, nv, &mut a)?;
    let kernel = match x.dtype {
        DType::C64 => "hu_pull_c8",
        DType::F64 => "hu_pull_f8",
        DType::C128 => "hu_pull_c16",
        _ => "hu_pull_f4",
    };
    let n = b * c * ni * nj * nk;
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.outputs[0]),
        Arg::P(grid),
        Arg::P(jac),
        u(jon),
        u(c),
        u(ni),
        u(nj),
        u(nk),
        Arg::L(n as u64),
    ];
    sim.run(kernel, n, &mut a)
}
