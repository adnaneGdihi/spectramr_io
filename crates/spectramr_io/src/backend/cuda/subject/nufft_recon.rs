//! The body of `NufftAdjointRecon` (`transforms::device::nufft_recon`): per item, the
//! coordinates (planned or scaled from the trajectory), the device plan on the host's geometry,
//! the DCF (planned, ramp or Pipe-Menon), the coils' samples spread (sorted), one batched inverse
//! cuFFT and the apodised crop into the first key, copied to the others; the identity affines.
//! Workspace: the tables, coordinates, weights, plan, samples, grids, cuFFT work area, and
//! Pipe-Menon's complex taps and grid.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::nufft::{self, fft, ops};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::kernels::nufft::Geometry;
use crate::transforms::device::nufft_recon::{PARAMS, shape};
use crate::transforms::device::{Call, Plan};

/// `[tables, coords, weights, plan, samples, grids, work, taps, pm grid, end]`.
fn regions(p: &Plan, call: &Call, l: &Launch, ord: i32) -> Result<(Geometry, [usize; 10], usize)> {
    let (st, (h, w), (a, s), c) = shape(call)?;
    let geo = st.geometry((h, w))?;
    let m = a * s;
    let wb = fft::work_bytes(l, ord, geo.grid, c)?;
    let j = geo.window.width;
    let sizes = [
        p.tables.len(),
        8 * m,
        4 * m,
        ops::Layout::new(&geo, m)?.bytes,
        8 * c * m,
        8 * c * geo.grid_len(),
        wb,
        16 * m * j,
        8 * geo.grid_len(),
    ];
    let mut r = [0; 10];
    for i in 0..9 {
        r[i + 1] = r[i] + aligned(sizes[i]);
    }
    Ok((geo, r, wb))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let l = nufft::launch(ctx.ordinal, 0)?;
    Ok(regions(p, call, &l, ctx.ordinal)?.1[9])
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let stream = dev.l.stream();
    let (sim, l) = (
        Sim::new(dev.ordinal, stream)?,
        nufft::launch(dev.ordinal, stream)?,
    );
    let (geo, r, wb) = regions(p, call, &l, dev.ordinal)?;
    let at = |i: usize| dev.at(r[i]);
    let (tab, coords, wts, plan, z, grid) = (at(0), at(1), at(2), at(3), at(4), at(5));
    let (work, taps, pmg) = ((at(6), wb), at(7), at(8));
    l.upload(tab, &p.tables)?;
    let q = |i: usize| p.params[i] as usize;
    let (key_mode, dcf, iters, h, w, a, s, c) = (q(0), q(1), q(2), q(3), q(4), q(5), q(6), q(7));
    let (readout, td, m) = (q(8), q(9), a * s);
    let b = (p.params.len() - PARAMS) / 4;
    let (k0, k1) = geo.grid;
    let j = geo.window.width;
    let keys = p.outputs.len() / 2;
    let per = 8 * c * h * w;
    for k in 0..b {
        let it = &p.params[PARAMS + 4 * k..PARAMS + 4 * k + 4];
        let kc = if key_mode == 1 {
            let t = bufs.inputs[1] + (4 * k * m * td) as u64;
            let mut args = [
                Arg::P(t),
                u(td),
                u(it[0] as usize),
                u(it[1] as usize),
                Arg::F(it[2] as f32),
                Arg::F(it[3] as f32),
                u(m),
                Arg::P(coords),
            ];
            sim.run("nr_coords", m, &mut args)?;
            coords
        } else {
            tab
        };
        let lay = ops::build_plan(&l, &geo, kc, m, plan)?;
        let pl = ops::Planned {
            geo: &geo,
            m,
            plan,
            lay,
        };
        let weights = match (key_mode, dcf) {
            (_, 0) => 0,
            (0, _) => tab + 8 * m as u64,
            (_, 1) => {
                let mut args = [Arg::P(kc), u(m), u(a), Arg::P(wts)];
                sim.0.run("nr_ramp", (1, 1), 1024, &mut args)?;
                wts
            }
            _ => {
                let (t0, t1) = (taps, taps + (8 * m * j) as u64);
                let even = |n: usize| u(usize::from(n.is_multiple_of(2)));
                let pp = |o: usize| Arg::P(plan + o as u64);
                let mut args = [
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
                sim.run("nr_pm_taps", m, &mut args)?;
                for _ in 0..iters {
                    let mut args = [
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
                    sim.run("nr_pm_spread", k0 * k1, &mut args)?;
                    let mut args = [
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
                    sim.run("nr_pm_gather", m, &mut args)?;
                }
                wts
            }
        };
        let x = bufs.inputs[0] + (8 * k * c * m) as u64;
        let n = c * m;
        let mut args = [
            Arg::P(x),
            Arg::P(z),
            u(a),
            u(s),
            u(readout),
            Arg::L(n as u64),
        ];
        sim.run("nr_gather", n, &mut args)?;
        pl.spread(&l, z, weights, grid, c, true)?;
        fft::fft_grids(&l, dev.ordinal, grid, geo.grid, c, work, true)?;
        let out = bufs.outputs[0] + (k * per) as u64;
        pl.crop(&l, grid, out, c)?;
        for &dst in &bufs.outputs[1..keys] {
            sim.0.copy(dst + (k * per) as u64, out, per)?;
        }
    }
    let eye = tab + (p.tables.len() - 128) as u64;
    for o in 0..keys {
        let mut args = [Arg::P(eye), Arg::P(bufs.outputs[keys + o]), u(b)];
        sim.run("ulf_eye", 16 * b, &mut args)?;
    }
    Ok(())
}
