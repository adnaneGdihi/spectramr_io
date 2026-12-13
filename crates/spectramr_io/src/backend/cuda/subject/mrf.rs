//! The body of `MRFSpiralTrajectorySimulation` (`transforms::device::mrf_spiral`): the magnitude
//! into `(B D C, H, W)` complex images, each placed on a zero `(2H, 2W)` grid, one forward cuFFT,
//! the uploaded kernel DFT, one inverse cuFFT, and `|.| s` of the top-left image back to `input`.
//! Workspace: the kernel table, the images, the grids, the cuFFT work area.

use super::non_cartesian::lift_kernel;
use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::transforms::device::non_cartesian::dims;
use crate::transforms::device::{Call, Plan, input};

/// `(table, images, grids, fft offset, fft bytes, total)`.
fn regions(p: &Plan, call: &Call, l: &Launch, ord: i32) -> Result<[usize; 6]> {
    let [b, c, h, w, d] = dims(call)?;
    let items = b * d * c;
    let tab = aligned(p.tables.len());
    let z = aligned(8 * items * h * w);
    let g = aligned(32 * items * h * w);
    let fb = plan::work_bytes(l, ord, 2 * h, 2 * w, items)?;
    Ok([0, tab, tab + z, tab + z + g, fb, tab + z + g + aligned(fb)])
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let sim = Sim::new(ctx.ordinal, 0)?;
    Ok(regions(p, call, &sim.0, ctx.ordinal)?[5])
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let [b, c, h, w, d] = dims(call)?;
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let r = regions(p, call, &sim.0, dev.ordinal)?;
    let (tab, z, g) = (dev.at(r[0]), dev.at(r[1]), dev.at(r[2]));
    let work = (dev.at(r[3]), r[4]);
    let (items, n) = (b * d * c, b * c * h * w * d);
    sim.0.upload(tab, &p.tables)?;
    let x = input(call, "input")?;
    let dims_args = [u(c), u(h), u(w), u(d)];
    let mut a = vec![Arg::P(bufs.inputs[0]), Arg::P(z)];
    a.extend(dims_args);
    a.push(Arg::L(n as u64));
    sim.run(lift_kernel(x.dtype), n, &mut a)?;
    let cells = 4 * h * w;
    let mut a = [
        Arg::P(z),
        Arg::P(g),
        u(h),
        u(w),
        Arg::L((items * cells) as u64),
    ];
    sim.run("mr_pad", items * cells, &mut a)?;
    plan::fft2(
        &sim.0,
        dev.ordinal,
        (2 * h, 2 * w),
        items,
        g,
        g,
        work,
        false,
    )?;
    let mut a = [
        Arg::P(g),
        Arg::P(tab),
        Arg::L(cells as u64),
        Arg::L((items * cells) as u64),
    ];
    sim.run("mr_mul", items * cells, &mut a)?;
    plan::fft2(&sim.0, dev.ordinal, (2 * h, 2 * w), items, g, g, work, true)?;
    let mut a = vec![
        Arg::P(g),
        Arg::P(bufs.outputs[0]),
        Arg::F(p.params[0] as f32),
    ];
    a.extend(dims_args);
    a.push(Arg::L(n as u64));
    sim.run("mr_mag", n, &mut a)?;
    if p.outputs.len() > 1 {
        dev.l
            .copy(bufs.outputs[1], bufs.inputs[0], n * x.dtype.size())?;
    }
    Ok(())
}
