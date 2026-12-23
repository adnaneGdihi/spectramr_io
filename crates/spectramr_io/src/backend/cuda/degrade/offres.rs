//! D59 `offres_blur_noncartesian` on the device: the host kernel's time-segmented NUFFT
//! ([`crate::degrade::offres`]) with every `(segment, sample, coil)` grid of a chunk of segments
//! in one batched cuFFT transform. The options, the segment count, the hat weights and the draw
//! are the host's own functions; the golden-angle trajectory and its ramp DCF are the host's and
//! uploaded; the plan (`kernels::nufft::cuda`), the gain probe, the smooth field and its peak are
//! built on the device. Per chunk `of_pad` writes `x exp(-i ω τ_l)` apodised onto the grids and
//! `of_accum` reads each sample from the segments its weight reaches, in segment order, into one
//! accumulator; the plain forward is subtracted the same way, then the weighted adjoint (the
//! sorted, deterministic spread) and `x + rec / g`. A given `b0_map_hz` is scaled on the host and
//! uploaded as the field with a unit peak, one plane per (sample, map channel); a given
//! trajectory and its times are uploaded as they are. A non-finite pixel spreads through the grid
//! DFT to its whole slice, as on the host. Extra workspace: [`Sizes`].

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::nufft;
use crate::backend::cuda::nufft::ops::{Layout as PlanLayout, Planned, build_plan};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::draws::Kind;
use crate::degrade::grid::unit_axis;
use crate::degrade::inputs::InputShapes;
use crate::degrade::offres::{OffresBlur, offres_segments, reserve_trajectory, segment_weights};
use crate::degrade::offres_inputs::{counts, readout, unit_map};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};
use crate::kernels::nufft::Geometry;
use crate::masks::traj::{golden_angle_radial, ramp_dcf};

/// Bytes of `(segment, item)` grids one chunk may hold; at least one segment always runs.
const GRID_BUDGET: usize = 256 << 20;
/// A launch's grid `y` extent: one block row per grid.
const MAX_Y: usize = 65_535;

/// Byte offsets inside the op's `extra` region, each 256-byte aligned.
struct Sizes {
    geo: Geometry,
    m: usize,
    /// Readout positions per weight-table row and field planes per sample.
    sps: usize,
    fields: usize,
    cycles: f64,
    chunk: usize,
    live: usize,
    plan: usize,
    lay: PlanLayout,
    traj: usize,
    dcf: usize,
    wtab: usize,
    tau: usize,
    axes: usize,
    uni: usize,
    field: usize,
    peak: usize,
    img: usize,
    acc: usize,
    grids: usize,
    work: usize,
    work_bytes: usize,
    bytes: usize,
}

/// The extra region of an offres call at θ != 0 (`None` at θ = 0: nothing runs).
fn sizes(
    shape: [usize; 4],
    theta: f64,
    o: &OffresBlur,
    inputs: &InputShapes,
    l: &Launch,
    ord: i32,
) -> Result<Option<Sizes>> {
    let [b, c, h, w] = shape;
    let n = counts(o, shape, inputs)?;
    let (sps, repeat) = (n.table, n.samples / n.table);
    if theta == 0.0 {
        return Ok(None);
    }
    let (cycles, segs) = offres_segments(o.max_cycles, theta, sps, repeat)?;
    reserve_trajectory(sps, repeat)?;
    // Given times are values, not shapes: bound the segments they reach (at most 3 per sample).
    let live = if n.given {
        segs.min(sps.saturating_mul(3))
    } else {
        let t_ro = readout(o, &n, &crate::degrade::Inputs::default())?;
        let (_, by_seg) = segment_weights(&t_ro.times, segs);
        by_seg.iter().filter(|s| !s.is_empty()).count()
    };
    let geo = Geometry::owner_default(h, w)?;
    let (m, fields) = (n.samples, n.fields);
    let lay = PlanLayout::new(&geo, m)?;
    let bc = b * c;
    let grid = 8 * geo.grid_len();
    if bc > MAX_Y {
        return Err(Error::Unsupported(format!(
            "offres_blur_noncartesian on CUDA runs at most {MAX_Y} (sample, coil) planes, got {bc}"
        )));
    }
    let chunk = (GRID_BUDGET / (grid * bc).max(1))
        .min(MAX_Y / bc)
        .clamp(1, live.max(1));
    let (k0, k1) = geo.grid;
    let mut need = plan::work_bytes(l, ord, k0, k1, chunk * bc)?;
    need = need.max(plan::work_bytes(l, ord, k0, k1, bc)?);
    need = need.max(plan::work_bytes(l, ord, k0, k1, 1)?);
    if live % chunk != 0 {
        need = need.max(plan::work_bytes(l, ord, k0, k1, (live % chunk) * bc)?);
    }
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    Ok(Some(Sizes {
        plan: take(lay.bytes),
        traj: take(8 * m),
        dcf: take(4 * m),
        wtab: take(4 * live * sps),
        tau: take(4 * live),
        axes: take(4 * (h + w)),
        uni: take(4 * 16 * b),
        field: take(4 * b * fields * h * w),
        peak: take(4 * b * fields),
        img: take(8 * h * w),
        acc: take(8 * bc * m),
        grids: take(grid * chunk.max(1) * bc),
        work: take(need),
        work_bytes: need,
        bytes: at,
        geo,
        m,
        sps,
        fields,
        cycles,
        chunk,
        live,
        lay,
    }))
}

pub(super) fn extra(call: &Call, opts: &[(String, Meta)], l: &Launch, ws: &WsCtx) -> Result<usize> {
    let ord = ws.ordinal;
    let o = bind(&OffresBlur::SPEC, opts, OffresBlur::read)?;
    // A refused call sizes nothing here; `run` raises it after the draw, in the host's order.
    // One the process cannot hold raises now, before the workspace is allocated.
    match sizes(call.shape, call.theta, &o, ws.inputs, l, ord) {
        Err(Error::Memory(m)) => Err(Error::Memory(m)),
        r => Ok(r.ok().flatten().map_or(0, |s| s.bytes)),
    }
}

pub(super) fn run(
    dev: &Dev,
    ctx: &Ctx,
    opts: &[(String, Meta)],
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(&OffresBlur::SPEC, opts, OffresBlur::read)?;
    let [b, c, h, w] = dev.shape;
    let shapes = InputShapes::from(ctx.inputs);
    let n = counts(&o, dev.shape, &shapes)?;
    let read = readout(&o, &n, ctx.inputs)?;
    let map = unit_map(dev.shape, n.fields, ctx.inputs)?;
    let draw = match map {
        Some(_) => None,
        None => {
            let u = ctx.draw("rand", Kind::Uniform, b, 16)?;
            u.sample(0)?;
            Some(u)
        }
    };
    let Some(z) = sizes(dev.shape, ctx.theta, &o, &shapes, &dev.l, dev.ordinal)? else {
        return Ok(Outcome::Identity);
    };
    if dev.lay.extra_bytes < z.bytes {
        return Err(Error::Value(format!(
            "offres workspace region of {} bytes, the call needs {}",
            dev.lay.extra_bytes, z.bytes
        )));
    }
    let at = |off: usize| dev.at(dev.lay.extra + off);
    let sps = z.sps;
    let (tau, by_seg) = segment_weights(
        &read.times,
        offres_segments(o.max_cycles, ctx.theta, sps, z.m / sps)?.1,
    );
    let live = by_seg.iter().filter(|s| !s.is_empty()).count();
    debug_assert!(live <= z.live);
    let mut wtab = vec![0f32; live * sps];
    let mut taus = Vec::with_capacity(live);
    for (seg, &t) in by_seg.iter().zip(&tau).filter(|(s, _)| !s.is_empty()) {
        let row = taus.len();
        seg.iter().for_each(|&(p, v)| wtab[row * sps + p] = v);
        taus.push(t);
    }
    let given = n.given;
    let traj = read
        .traj
        .unwrap_or_else(|| golden_angle_radial(sps, z.m / sps));
    let dcf = ramp_dcf(&traj, n.spokes);
    let mut kk = traj.kx.clone();
    kk.extend(&traj.ky);
    let mut axes = unit_axis(h);
    axes.extend(unit_axis(w));
    let l = &dev.l;
    l.upload(at(z.traj), &kk)?;
    l.upload(at(z.dcf), &dcf)?;
    l.upload(at(z.wtab), &wtab)?;
    l.upload(at(z.tau), &taus)?;
    l.upload(at(z.axes), &axes)?;
    let nl = nufft::launch(dev.ordinal, l.stream())?;
    let lay = build_plan(&nl, &z.geo, at(z.traj), z.m, at(z.plan))?;
    debug_assert_eq!(lay, z.lay);
    let p = Planned {
        geo: &z.geo,
        m: z.m,
        plan: at(z.plan),
        lay,
    };
    let (k0, k1) = z.geo.grid;
    let work = (at(z.work), z.work_bytes);
    let fft = |grid: u64, items: usize, inverse: bool| {
        plan::fft2(l, dev.ordinal, (k0, k1), items, grid, grid, work, inverse)
    };
    let (img, acc, grids) = (at(z.img), at(z.acc), at(z.grids));
    let apod = |o: usize| Arg::P(at(z.plan) + o as u64);
    // The on-resonance gain: the forward and weighted adjoint of a centred impulse, kept in `img`.
    dev.run("of_impulse", h * w, &mut [Arg::P(img), u(h), u(w)])?;
    p.pad(&nl, img, grids, 1)?;
    fft(grids, 1, false)?;
    p.interp(&nl, grids, acc, 1)?;
    p.spread(&nl, acc, at(z.dcf), grids, 1, true)?;
    fft(grids, 1, true)?;
    p.crop(&nl, grids, img, 1)?;
    let planes = b * z.fields;
    if let Some(v) = &map {
        l.upload(at(z.field), v)?;
        // of_pad divides by the peak: the map is already unit.
        l.upload(at(z.peak), &vec![1f32; planes])?;
    } else if let Some(draw) = &draw {
        // The unit-peak smooth field per sample and its peak bits.
        let mut uni = Vec::with_capacity(16 * b);
        for s in 0..b {
            uni.extend(draw.sample(s)?);
        }
        l.upload(at(z.uni), &uni)?;
        l.zero(at(z.peak), 4 * b)?;
        let mut a = [
            Arg::P(at(z.uni)),
            u(b),
            u(h),
            u(w),
            Arg::F(1.5),
            Arg::P(at(z.axes)),
            Arg::P(at(z.field)),
            Arg::P(at(z.peak)),
        ];
        dev.run("of_field", b * h * w, &mut a)?;
    }
    let bc = b * c;
    let scale = (2.0 * std::f64::consts::PI * (z.cycles / read.t_ro)) as f32;
    l.zero(acc, 8 * bc * z.m)?;
    let blocks = |n: usize, items: usize| ((n.div_ceil(256)) as u32, items as u32);
    let pad = |src: u64, l0: usize, n: usize, phased: bool| -> Result<()> {
        let mut a = [
            Arg::P(src),
            Arg::P(at(z.field)),
            Arg::P(at(z.peak)),
            Arg::P(at(z.tau)),
            u(l0),
            u(bc),
            u(c / z.fields),
            u(h),
            u(w),
            u(k0),
            u(k1),
            apod(lay.apod0),
            apod(lay.apod1),
            Arg::F(scale),
            Arg::U(phased.into()),
            Arg::P(grids),
        ];
        l.run("of_pad", blocks(k0 * k1, n * bc), 256, &mut a)
    };
    let accum = |l0: usize, n: usize, wt: u64| -> Result<()> {
        let mut a = [
            Arg::P(grids),
            u(z.m),
            u(sps),
            u(k0),
            u(k1),
            u(z.geo.window.width),
            apod(lay.base),
            apod(lay.w0),
            apod(lay.w1),
            Arg::P(wt),
            u(l0),
            u(n),
            u(bc),
            Arg::P(acc),
        ];
        l.run("of_accum", blocks(z.m, bc), 256, &mut a)
    };
    let mut l0 = 0;
    while l0 < live {
        let n = z.chunk.min(live - l0);
        pad(x, l0, n, true)?;
        // The work area is sized for whole chunks; a given trajectory's remainder runs one.
        fft(grids, if given { z.chunk } else { n } * bc, false)?;
        accum(l0, n, at(z.wtab))?;
        l0 += n;
    }
    // `s_0`: the plain forward, subtracted (a null weight table means weight -1, one segment).
    pad(x, 0, 1, false)?;
    fft(grids, bc, false)?;
    accum(0, 1, 0)?;
    p.spread(&nl, acc, at(z.dcf), grids, bc, true)?;
    fft(grids, bc, true)?;
    let mut a = [
        Arg::P(grids),
        Arg::P(x),
        Arg::P(img),
        u(h),
        u(w),
        u(k0),
        u(k1),
        apod(lay.apod0),
        apod(lay.apod1),
        Arg::P(out),
    ];
    l.run("of_crop_add", blocks(h * w, bc), 256, &mut a)?;
    Ok(Outcome::Computed)
}
