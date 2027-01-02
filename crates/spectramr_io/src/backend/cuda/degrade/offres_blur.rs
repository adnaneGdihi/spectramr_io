//! The pass of D59 `offres_blur_noncartesian` on the device ([`super::offres`] for a slice batch,
//! [`super::volume`] for a volume): `planes` complex `H x W` images under unit-peak (or
//! peak-and-field) off-resonance planes already on the device. The trajectory, its weights and the
//! NUFFT plan are built here from the host's [`Blur`]; per chunk of segments `of_pad` writes
//! `x exp(-i om tau_l)` apodised onto the grids and `of_accum` reads each sample from the segments
//! its weight reaches, in segment order; the plain forward is subtracted the same way, then the
//! weighted adjoint and `x + rec / g`. Memory: [`Sizes`], from one caller-given region.

use crate::backend::cuda::degrade::BLOCK;
use crate::backend::cuda::nufft;
use crate::backend::cuda::nufft::ops::{Layout as PlanLayout, Planned, build_plan};
use crate::backend::cuda::runtime::common::{aligned, grid_checked, u};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::degrade::offres::segment_weights;
use crate::degrade::offres_blur::Blur;
use crate::degrade::offres_inputs::Counts;
use crate::kernels::nufft::Geometry;
use crate::masks::traj::{golden_angle_radial, ramp_dcf};

/// Bytes of `(segment, item)` grids one chunk may hold; at least one segment always runs.
const GRID_BUDGET: usize = 256 << 20;
/// A launch's grid `y` extent: one block row per grid.
const MAX_Y: usize = 65_535;

/// Byte offsets inside the blur's region, each 256-byte aligned.
pub(super) struct Sizes {
    geo: Geometry,
    planes: usize,
    chunk: usize,
    live: usize,
    plan: usize,
    lay: PlanLayout,
    traj: usize,
    dcf: usize,
    wtab: usize,
    tau: usize,
    img: usize,
    acc: usize,
    grids: usize,
    work: usize,
    work_bytes: usize,
    pub bytes: usize,
}

/// The region of `planes` `h x w` images at `live` segments of `n` samples.
pub(super) fn sizes(
    ordinal: i32,
    [planes, h, w]: [usize; 3],
    n: &Counts,
    live: usize,
) -> Result<Sizes> {
    let (m, sps) = (n.samples, n.table);
    let geo = Geometry::owner_default(h, w)?;
    let lay = PlanLayout::new(&geo, m)?;
    let grid = 8 * geo.grid_len();
    if planes > MAX_Y {
        return Err(Error::Unsupported(format!(
            "offres_blur_noncartesian on CUDA runs at most {MAX_Y} planes, got {planes}"
        )));
    }
    let chunk = (GRID_BUDGET / (grid * planes).max(1))
        .min(MAX_Y / planes)
        .clamp(1, live.max(1));
    let (k0, k1) = geo.grid;
    let mut need = 0;
    for grids in [chunk * planes, planes, 1, (live % chunk) * planes] {
        if grids > 0 {
            let bytes = plan::work_bytes_at(ordinal, &[k0, k1], grids, Precision::C64)?;
            need = need.max(bytes);
        }
    }
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    Ok(Sizes {
        plan: take(lay.bytes),
        traj: take(8 * m),
        dcf: take(4 * m),
        wtab: take(4 * live * sps),
        tau: take(4 * live),
        img: take(8 * h * w),
        acc: take(8 * planes * m),
        grids: take(grid * chunk * planes),
        work: take(need),
        work_bytes: need,
        bytes: at,
        geo,
        planes,
        chunk,
        live,
        lay,
    })
}

/// The segments a readout's weights reach.
pub(super) fn live_segments(times: &[f32], segments: usize) -> usize {
    let (_, by_seg) = segment_weights(times, segments);
    by_seg.iter().filter(|s| !s.is_empty()).count()
}

/// The field planes on the device.
pub(super) struct FieldPlanes {
    pub field: u64,
    /// The peak bits of every `per_peak` planes, or 0 for a field of unit peak.
    pub peak: u64,
    pub per_peak: usize,
    /// Image `i` reads plane `(i / group) per + i % per`.
    pub group: usize,
    pub per: usize,
}

/// The blur of the images at `x` into `out`, in the region `base` of `z`.
pub(super) fn run(
    (l, ordinal): (&Launch, i32),
    blur: &Blur,
    z: &Sizes,
    base: u64,
    f: &FieldPlanes,
    (x, out): (u64, u64),
) -> Result<()> {
    let at = |off: usize| base + off as u64;
    let (n, read, items) = (&blur.n, &blur.read, z.planes);
    let (m, sps) = (n.samples, n.table);
    let (h, w) = z.geo.image;
    let (tau, by_seg) = segment_weights(&read.times, blur.segments);
    let live = by_seg.iter().filter(|s| !s.is_empty()).count();
    debug_assert!(live <= z.live);
    let mut wtab = vec![0f32; live * sps];
    let mut taus = Vec::with_capacity(live);
    for (seg, &t) in by_seg.iter().zip(&tau).filter(|(s, _)| !s.is_empty()) {
        let row = taus.len();
        seg.iter().for_each(|&(p, v)| wtab[row * sps + p] = v);
        taus.push(t);
    }
    let traj = read
        .traj
        .clone()
        .unwrap_or_else(|| golden_angle_radial(sps, m / sps));
    let dcf = ramp_dcf(&traj, n.spokes);
    let mut kk = traj.kx.clone();
    kk.extend(&traj.ky);
    l.upload(at(z.traj), &kk)?;
    l.upload(at(z.dcf), &dcf)?;
    l.upload(at(z.wtab), &wtab)?;
    l.upload(at(z.tau), &taus)?;
    let nl = nufft::launch(ordinal, l.stream())?;
    let lay = build_plan(&nl, &z.geo, at(z.traj), m, at(z.plan))?;
    debug_assert_eq!(lay, z.lay);
    let p = Planned {
        geo: &z.geo,
        m,
        plan: at(z.plan),
        lay,
    };
    let (k0, k1) = z.geo.grid;
    let work = (at(z.work), z.work_bytes);
    let fft = |grid: u64, batch: usize, inverse: bool| {
        plan::fft2(l, ordinal, (k0, k1), batch, grid, grid, work, inverse)
    };
    let (img, acc, grids) = (at(z.img), at(z.acc), at(z.grids));
    let apod = |o: usize| Arg::P(at(z.plan) + o as u64);
    // The on-resonance gain: the forward and weighted adjoint of a centred impulse, kept in `img`.
    let impulse = &mut [Arg::P(img), u(h), u(w)];
    l.run("of_impulse", grid_checked(h * w)?, BLOCK, impulse)?;
    p.pad(&nl, img, grids, 1)?;
    fft(grids, 1, false)?;
    p.interp(&nl, grids, acc, 1)?;
    p.spread(&nl, acc, at(z.dcf), grids, 1, true)?;
    fft(grids, 1, true)?;
    p.crop(&nl, grids, img, 1)?;
    l.zero(acc, 8 * items * m)?;
    let blocks = |n: usize, rows: usize| (n.div_ceil(256) as u32, rows as u32);
    let pad = |src: u64, l0: usize, n: usize, phased: bool| -> Result<()> {
        let mut a = [
            Arg::P(src),
            Arg::P(f.field),
            Arg::P(f.peak),
            u(f.per_peak),
            Arg::P(at(z.tau)),
            u(l0),
            u(items),
            u(f.group),
            u(f.per),
            u(h),
            u(w),
            u(k0),
            u(k1),
            apod(lay.apod0),
            apod(lay.apod1),
            Arg::F(blur.scale()),
            Arg::U(phased.into()),
            Arg::P(grids),
        ];
        l.run("of_pad", blocks(k0 * k1, n * items), 256, &mut a)
    };
    let accum = |l0: usize, n: usize, wt: u64| -> Result<()> {
        let mut a = [
            Arg::P(grids),
            u(m),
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
            u(items),
            Arg::P(acc),
        ];
        l.run("of_accum", blocks(m, items), 256, &mut a)
    };
    let mut l0 = 0;
    while l0 < live {
        let n = z.chunk.min(live - l0);
        pad(x, l0, n, true)?;
        // The work area is sized for whole chunks; a given trajectory's remainder runs one.
        fft(grids, if blur.n.given { z.chunk } else { n } * items, false)?;
        accum(l0, n, at(z.wtab))?;
        l0 += n;
    }
    // `s_0`: the plain forward, subtracted (a null weight table means weight -1, one segment).
    pad(x, 0, 1, false)?;
    fft(grids, items, false)?;
    accum(0, 1, 0)?;
    p.spread(&nl, acc, at(z.dcf), grids, items, true)?;
    fft(grids, items, true)?;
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
    l.run("of_crop_add", blocks(h * w, items), 256, &mut a)?;
    Ok(())
}
