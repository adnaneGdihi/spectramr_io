//! The body of `NonCartesianSimulationTransform` (`transforms::device::non_cartesian`): the
//! magnitude into the NUFFT batch, the plan built on the device from the uploaded trajectory,
//! the forward NUFFT straight into `measured_kspace`, each item's noise, the weighted adjoint and
//! `|.|` back to `input`. Workspace: the tables, the device plan, the complex batch, the
//! oversampled grids, the cuFFT work area and one item's noise fields.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::degrade as deg;
use crate::backend::cuda::nufft::{self, fft, ops};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::kernels::nufft::Geometry;
use crate::transforms::device::non_cartesian::dims;
use crate::transforms::device::{Call, Plan, input};

pub(super) struct Regions {
    pub tab: usize,
    pub plan: usize,
    pub z: usize,
    pub grid: usize,
    pub fft: (usize, usize),
    pub noise: usize,
    pub bytes: usize,
}

/// The regions of a NUFFT stage on `items` images of `(h, w)` with `m` samples and `extra` bytes
/// of its own after them.
pub(super) fn regions(
    l: &Launch,
    ord: i32,
    (h, w): (usize, usize),
    m: usize,
    items: usize,
    tab: usize,
    extra: usize,
) -> Result<(Geometry, Regions)> {
    let geo = Geometry::owner_default(h, w)?;
    let mut at = 0;
    let mut take = |n: usize| {
        let o = at;
        at += aligned(n);
        o
    };
    let tab = take(tab);
    let plan = take(ops::Layout::new(&geo, m)?.bytes);
    let z = take(8 * items * h * w);
    let grid = take(8 * items * geo.grid_len());
    let fb = fft::work_bytes(l, ord, geo.grid, items)?;
    let fft = (take(fb), fb);
    let noise = take(extra);
    Ok((
        geo,
        Regions {
            tab,
            plan,
            z,
            grid,
            fft,
            noise,
            bytes: at,
        },
    ))
}

fn sizes(p: &Plan, call: &Call) -> Result<([usize; 5], usize)> {
    Ok((dims(call)?, p.params[0] as usize))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    let ([b, c, h, w, d], m) = sizes(p, call)?;
    let ord = ctx.ordinal;
    let l = nufft::launch(ord, 0)?;
    let (_, r) = regions(&l, ord, (h, w), m, b * d * c, 12 * m, 8 * d * c * m)?;
    Ok(r.bytes)
}

/// The lift kernel of the input's dtype.
pub(super) fn lift_kernel(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "nc_lift_f8",
        DType::C64 => "nc_lift_c8",
        DType::C128 => "nc_lift_c16",
        _ => "nc_lift_f4",
    }
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let ([b, c, h, w, d], m) = sizes(p, call)?;
    let stream = dev.l.stream();
    let (sim, l) = (
        Sim::new(dev.ordinal, stream)?,
        nufft::launch(dev.ordinal, stream)?,
    );
    let items = b * d * c;
    let (geo, r) = regions(&l, dev.ordinal, (h, w), m, items, 12 * m, 8 * d * c * m)?;
    let (tab, plan, z, grid) = (dev.at(r.tab), dev.at(r.plan), dev.at(r.z), dev.at(r.grid));
    let work = (dev.at(r.fft.0), r.fft.1);
    l.upload(tab, &p.tables)?;
    let lay = ops::build_plan(&l, &geo, tab, m, plan)?;
    let pl = ops::Planned {
        geo: &geo,
        m,
        plan,
        lay,
    };
    let n = b * c * h * w * d;
    let x = input(call, "input")?;
    let geo_args = [u(c), u(h), u(w), u(d)];
    let mut a = vec![Arg::P(bufs.inputs[0]), Arg::P(z)];
    a.extend(geo_args);
    a.push(Arg::L(n as u64));
    sim.run(lift_kernel(x.dtype), n, &mut a)?;
    let ksp = bufs.outputs[1];
    pl.pad(&l, z, grid, items)?;
    fft::fft_grids(&l, dev.ordinal, grid, geo.grid, items, work, false)?;
    pl.interp(&l, grid, ksp, items)?;
    if p.params[2] != 0.0 {
        let per = d * c * m;
        let nz = dev.at(r.noise);
        let seeds = call.seeds.unwrap_or(&[]);
        for (k, &seed) in seeds.iter().enumerate().take(b) {
            deg::draws(dev.ordinal, stream, seed, 0, 2 * per, true, nz)?;
            let mut a = [
                Arg::P(ksp + (8 * k * per) as u64),
                Arg::P(nz),
                Arg::F(p.params[1] as f32),
                Arg::L(per as u64),
            ];
            sim.run("nc_noise", per, &mut a)?;
        }
    }
    pl.spread(&l, ksp, tab + 8 * m as u64, grid, items, true)?;
    fft::fft_grids(&l, dev.ordinal, grid, geo.grid, items, work, true)?;
    pl.crop(&l, grid, z, items)?;
    let mut a = vec![Arg::P(z), Arg::P(bufs.outputs[0]), Arg::F(1.0)];
    a.extend(geo_args);
    a.push(Arg::L(n as u64));
    sim.run("nc_mag", n, &mut a)?;
    for (j, (off, len)) in [(0usize, 2 * m), (8 * m, m)].into_iter().enumerate() {
        let mut a = [
            Arg::P(tab + off as u64),
            Arg::P(bufs.outputs[2 + j]),
            Arg::L(len as u64),
            Arg::L((b * len) as u64),
        ];
        sim.run("nc_bcast", b * len, &mut a)?;
    }
    if p.outputs.len() > 4 {
        dev.l
            .copy(bufs.outputs[4], bufs.inputs[0], n * x.dtype.size())?;
    }
    Ok(())
}
