//! The body of `NufftAdjointRecon` (`transforms::device::nufft_recon`): per item on its own
//! geometry, the coordinates (planned or scaled from the trajectory), the device plan, the DCF
//! (planned, ramp or Pipe-Menon), the coils' samples spread (sorted), one batched inverse cuFFT
//! and the apodised crop into the first key, copied to the others; the identity affines.
//! Workspace (the largest item geometry): the tables, coordinates, weights, plan, samples, grids,
//! cuFFT work area, and Pipe-Menon's complex taps and grid.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::nufft::{self, fft, ops};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::kernels::nufft::Geometry;
use crate::transforms::device::nufft_recon::{PARAMS, PER, shape};
use crate::transforms::device::{Call, Plan};

type Regions = (Vec<Geometry>, [usize; 10], usize);

/// Each item's geometry, `[tables, coords, weights, plan, samples, grids, work, taps, pm grid,
/// end]` sized for the largest, and the cuFFT work bytes.
fn regions(p: &Plan, call: &Call, l: &Launch, ord: i32) -> Result<Regions> {
    let (sts, hw, m, c) = shape(call)?;
    let b = (p.params.len() - PARAMS) / PER;
    let geos: Vec<Geometry> = (sts.iter().take(b))
        .map(|s| s.geometry(hw))
        .collect::<Result<_>>()?;
    let mut big = [0usize; 4];
    for g in &geos {
        let wb = fft::work_bytes(l, ord, g.grid, c)?;
        let lay = ops::Layout::new(g, m)?.bytes;
        let v = [g.grid_len(), g.window.width, wb, lay];
        big.iter_mut().zip(v).for_each(|(a, v)| *a = (*a).max(v));
    }
    let [cells, j, wb, lay] = big;
    let sizes = [
        p.tables.len(),
        8 * m,
        4 * m,
        lay,
        8 * c * m,
        8 * c * cells,
        wb,
        16 * m * j,
        8 * cells,
    ];
    let mut r = [0; 10];
    for i in 0..9 {
        r[i + 1] = r[i] + aligned(sizes[i]);
    }
    Ok((geos, r, wb))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let l = nufft::launch(ctx.ordinal, 0)?;
    Ok(regions(p, call, &l, ctx.ordinal)?.1[9])
}

/// Pipe-Menon's weights of the item's built plan into `wts`; `bufs` are the taps, its grid and
/// the weights.
fn pipe_menon(
    sim: &Sim,
    pl: &ops::Planned,
    kc: u64,
    (h, w, iters): (usize, usize, usize),
    (taps, pmg, wts): (u64, u64, u64),
) -> Result<()> {
    let (m, j, (k0, k1)) = (pl.m, pl.geo.window.width, pl.geo.grid);
    let (t0, t1) = (taps, taps + (8 * m * j) as u64);
    let even = |n: usize| u(usize::from(n.is_multiple_of(2)));
    let pp = |o: usize| Arg::P(pl.plan + o as u64);
    let lay = &pl.lay;
    let mut a = [
        Arg::P(kc),
        u(m),
        u(j),
        u(k0),
        u(k1),
        even(h),
        even(w),
        pp(lay.w0),
        pp(lay.w1),
        Arg::P(t0),
        Arg::P(t1),
        Arg::P(wts),
    ];
    sim.run("nr_pm_taps", m, &mut a)?;
    for _ in 0..iters {
        let mut a = [
            Arg::P(t0),
            Arg::P(t1),
            Arg::P(wts),
            u(k0),
            u(k1),
            u(j),
            pp(lay.start),
            pp(lay.order),
            Arg::P(pmg),
        ];
        sim.run("nr_pm_spread", k0 * k1, &mut a)?;
        let mut a = [
            Arg::P(t0),
            Arg::P(t1),
            Arg::P(pmg),
            pp(lay.base),
            u(m),
            u(k0),
            u(k1),
            u(j),
            Arg::P(wts),
        ];
        sim.run("nr_pm_gather", m, &mut a)?;
    }
    Ok(())
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let stream = dev.l.stream();
    let (sim, l) = (
        Sim::new(dev.ordinal, stream)?,
        nufft::launch(dev.ordinal, stream)?,
    );
    let (geos, r, wb) = regions(p, call, &l, dev.ordinal)?;
    let at = |i: usize| dev.at(r[i]);
    let (tab, coords, wts, plan, z, grid) = (at(0), at(1), at(2), at(3), at(4), at(5));
    let (work, taps, pmg) = ((at(6), wb), at(7), at(8));
    l.upload(tab, &p.tables)?;
    let q = |i: usize| p.params[i] as usize;
    let (h, w, c, m, td) = (q(0), q(1), q(2), q(3), q(4));
    let keys = p.outputs.len() / 2;
    let per = 8 * c * h * w;
    for (k, geo) in geos.iter().enumerate() {
        let it = &p.params[PARAMS + PER * k..PARAMS + PER * (k + 1)];
        let f = |i: usize| it[i] as usize;
        let (key_mode, dcf, iters, readout, a, s) = (f(0), f(1), f(2), f(3), f(4), f(5));
        let kc = if key_mode == 1 {
            let t = bufs.inputs[1] + (4 * k * m * td) as u64;
            let mut args = [
                Arg::P(t),
                u(td),
                u(f(6)),
                u(f(7)),
                Arg::F(it[8] as f32),
                Arg::F(it[9] as f32),
                u(m),
                Arg::P(coords),
            ];
            sim.run("nr_coords", m, &mut args)?;
            coords
        } else {
            tab + 4 * f(10) as u64
        };
        let lay = ops::build_plan(&l, geo, kc, m, plan)?;
        let pl = ops::Planned { geo, m, plan, lay };
        let weights = match (key_mode, dcf) {
            (_, 0) => 0,
            (0, _) => tab + 4 * f(11) as u64,
            (_, 1) => {
                let mut args = [Arg::P(kc), u(m), u(a), Arg::P(wts)];
                sim.0.run("nr_ramp", (1, 1), 1024, &mut args)?;
                wts
            }
            _ => {
                pipe_menon(&sim, &pl, kc, (h, w, iters), (taps, pmg, wts))?;
                wts
            }
        };
        let x = bufs.inputs[0] + (8 * k * c * m) as u64;
        let n = (c * m) as u64;
        let mut args = [Arg::P(x), Arg::P(z), u(a), u(s), u(readout), Arg::L(n)];
        sim.run("nr_gather", c * m, &mut args)?;
        pl.spread(&l, z, weights, grid, c, true)?;
        fft::fft_grids(&l, dev.ordinal, grid, geo.grid, c, work, true)?;
        let out = bufs.outputs[0] + (k * per) as u64;
        pl.crop(&l, grid, out, c)?;
        for &dst in &bufs.outputs[1..keys] {
            sim.0.copy(dst + (k * per) as u64, out, per)?;
        }
    }
    let eye = tab + (p.tables.len() - 128) as u64;
    for &dst in &bufs.outputs[keys..] {
        let mut args = [Arg::P(eye), Arg::P(dst), u(geos.len())];
        sim.run("ulf_eye", 16 * geos.len(), &mut args)?;
    }
    Ok(())
}
