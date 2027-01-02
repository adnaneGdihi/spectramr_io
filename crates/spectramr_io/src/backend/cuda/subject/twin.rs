//! The body of `DigitalTwinDegradation` (`transforms::device::digital_twin`): `tw_join`, one
//! inverse cuFFT over every item's planes, then per item `tw_cut`, the planned device twin
//! (`degrade::apply_twin_plan`) and `tw_place`, one forward cuFFT and `tw_split`.
//! Workspace: the shifted k-space grid `8 B D C PE RO`, the twin's input and output windows, the
//! twin's own workspace (the largest item's), the cuFFT work area.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::degrade as deg;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::transforms::device::digital_twin::{dims, twins};
use crate::transforms::device::{Call, Plan};

struct Regions {
    grid: usize,
    win: usize,
    twin: usize,
    fft: usize,
}

/// Item `k`'s window `(o, n)` from the params.
fn window(p: &Plan, k: usize) -> ([usize; 2], [usize; 2]) {
    let v = &p.params[2 + 5 * k..6 + 5 * k];
    (
        [v[0] as usize, v[1] as usize],
        [v[2] as usize, v[3] as usize],
    )
}

fn regions(p: &Plan, call: &Call, l: &Launch, ord: i32) -> Result<Regions> {
    let pe_w = p.params[0] != 0.0;
    let ([c, ..], [np, nr]) = dims(call, pe_w)?;
    let b = call.items.len();
    let d = dims(call, pe_w)?.0[3];
    let (mut win, mut twin) = (0, 0);
    for k in 0..b {
        let (_, n) = window(p, k);
        win = win.max(aligned(8 * d * c * n[0] * n[1]));
        twin = twin.max(deg::twin_plan_workspace([d, c, n[0], n[1]], ord)?.bytes);
    }
    Ok(Regions {
        grid: aligned(8 * b * d * c * np * nr),
        win,
        twin: aligned(twin),
        fft: plan::work_bytes(l, ord, np, nr, b * d * c)?,
    })
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let ord = ctx.ordinal;
    let sim = Sim::new(ord, 0)?;
    let r = regions(p, call, &sim.0, ord)?;
    Ok(r.grid + 2 * r.win + r.twin + r.fft)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let twins = twins(call)?;
    let pe_w = twins[0].pe_w;
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let r = regions(p, call, &sim.0, dev.ordinal)?;
    let ([c, w, h, d], [np, nr]) = dims(call, pe_w)?;
    let b = call.items.len();
    let g = dev.at(0);
    let (tin, tout) = (dev.at(r.grid), dev.at(r.grid + r.win));
    let tws = dev.at(r.grid + 2 * r.win);
    let work = (dev.at(r.grid + 2 * r.win + r.twin), r.fft);
    let n = b * c * w * h * d;
    let s = (1.0 / ((np * nr) as f64).sqrt()) as f32;
    let layout = |name: &str, src: u64, dst: u64, scale: bool| -> Result<()> {
        let mut a = vec![
            Arg::P(src),
            Arg::P(dst),
            u(c),
            u(w),
            u(h),
            u(d),
            Arg::U(pe_w.into()),
        ];
        if scale {
            a.push(Arg::F(s));
        }
        a.push(Arg::L(n as u64));
        sim.run(name, n, &mut a)
    };
    layout("tw_join", bufs.inputs[0], g, false)?;
    plan::fft2(&sim.0, dev.ordinal, (np, nr), b * d * c, g, g, work, true)?;
    let stream = dev.l.stream();
    for (k, twin) in twins.iter().enumerate() {
        let (o, nw) = window(p, k);
        let gk = g + (8 * k * d * c * np * nr) as u64;
        let m = d * c * nw[0] * nw[1];
        let mut a = [
            Arg::P(gk),
            Arg::P(tin),
            u(np),
            u(nr),
            u(o[0]),
            u(o[1]),
            u(nw[0]),
            u(nw[1]),
            Arg::F(s),
            Arg::L(m as u64),
        ];
        sim.run("tw_cut", m, &mut a)?;
        let shape = [d, c, nw[0], nw[1]];
        let bf = deg::Buffers {
            x: tin,
            out: tout,
            workspace: (tws, r.twin),
            status: 0,
            record: (0, 0, 0),
        };
        let master = p.params[1 + 5 * k] as i128;
        deg::apply_twin_plan(shape, &twin.plan, master, (dev.ordinal, stream), bf)?;
        let full = d * c * np * nr;
        let mut a = [
            Arg::P(tout),
            Arg::P(gk),
            u(np),
            u(nr),
            u(o[0]),
            u(o[1]),
            u(nw[0]),
            u(nw[1]),
            Arg::L(full as u64),
        ];
        sim.run("tw_place", full, &mut a)?;
    }
    plan::fft2(&sim.0, dev.ordinal, (np, nr), b * d * c, g, g, work, false)?;
    layout("tw_split", g, bufs.outputs[0], true)?;
    if p.outputs.len() > 1 {
        dev.l.copy(bufs.outputs[1], bufs.inputs[0], 4 * 2 * n)?;
    }
    Ok(())
}
