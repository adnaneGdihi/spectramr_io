//! The body of `ESPIRiTSensitivityTransform` (`transforms::device::espirit`): Gram leaves, their
//! sum, one calibration block per (item, slice), the row twiddles, a fixed-size pixel grid with
//! its eigen scratch, the magnitude and the ACS fraction. Workspace (all per mat unless noted):
//! leaves, Gram/projector, calibration scratch, correlation, rows, the twiddle table (once),
//! the keep counts and the pixel scratch (per pixel thread).

use super::super::{Buffers, Dev, SizeCtx, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch};

use crate::backend::cuda::runtime::common::BLOCK;
const LEAF: usize = 2048;
/// `EC_CALIB_THREADS` in espirit.cu.
const CALIB_THREADS: u32 = 512;
/// `EC_LU_CHUNK` in espirit.cu: factorisations held at once, six float64 vectors each.
const LU_CHUNK: usize = 64;
/// `EC_TD_THREADS` in espirit_td.cu.
const TD_THREADS: u32 = 256;
/// Per-mat clock64 words of the `ec-profile` build (espirit.cu `EC_MARK`).
#[cfg(feature = "ec-profile")]
const PROF: usize = 8;
#[cfg(not(feature = "ec-profile"))]
const PROF: usize = 0;
/// Pixel threads at most: the eigen scratch is per thread, so this caps it.
const PIXEL_THREADS: usize = 1 << 16;

struct G {
    mats: usize,
    c: usize,
    h: usize,
    w: usize,
    d: usize,
    k: usize,
    u: usize,
    span: usize,
    patches: usize,
    pcols: usize,
    leaves: usize,
    nt: usize,
}

fn dims(p: &Plan, call: &Call) -> Result<G> {
    let q = |i: usize| p.params[i] as usize;
    let (c, h, w, d, k) = (q(0), q(1), q(2), q(3), q(4));
    let (ah, aw) = (q(7), q(9));
    let (prow, pcols) = (ah + 1 - k, aw + 1 - k);
    let mats = batch(call)? * d;
    Ok(G {
        mats,
        c,
        h,
        w,
        d,
        k,
        u: k * k * c,
        span: 2 * k - 1,
        patches: prow * pcols,
        pcols,
        leaves: (prow * pcols).div_ceil(LEAF).max(1),
        nt: (mats * h * w).clamp(1, PIXEL_THREADS),
    })
}

/// Byte sizes: leaves, gram, scratch (complex), scratch (real), r, rows, table, keep, pixel
/// complex, pixel real, reduction scalars.
fn sizes(g: &G, table: usize) -> [usize; 11] {
    let (m, u) = (g.mats, g.u);
    let nn = u * u;
    let cc = g.c * g.c;
    [
        aligned(m * g.leaves * (u * (u + 1) / 2) * 16),
        aligned(m * nn * 16),
        aligned(m * (3 * nn + 2 * u) * 16),
        aligned(m * (nn + (10 + 6 * LU_CHUNK) * u + PROF) * 8),
        aligned(m * g.span * g.span * cc * 16),
        aligned(m * g.h * g.span * cc * 16),
        aligned(table),
        aligned(m * 4),
        aligned(g.nt * (4 * cc + 3 * g.c) * 16),
        aligned(g.nt * 10 * g.c * 8),
        aligned(m * 8 * 8),
    ]
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    Ok(sizes(&dims(p, call)?, p.tables.len()).iter().sum())
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let co = Coils::new(dev)?;
    let g = dims(p, call)?;
    let b = g.mats / g.d;
    let sz = sizes(&g, p.tables.len());
    let mut at = [0u64; 11];
    let mut off = 0;
    for (i, s) in sz.iter().enumerate() {
        at[i] = dev.at(off);
        off += s;
    }
    let [leaves, gram, zs, rs, r, rows, table, keep, pz, pr, sh] = at;
    co.l.upload(table, &p.tables)?;
    let (kind, wide) = (p.params[5] as u32, p.params[11] == 1.0);
    let (r0, c0) = (p.params[6] as u32, p.params[8] as u32);
    let x = bufs.inputs[0];
    let pairs = g.u * (g.u + 1) / 2;
    let mut a = [
        Arg::P(x),
        Arg::U(kind),
        u(b),
        u(g.c),
        u(g.h),
        u(g.w),
        u(g.d),
        Arg::U(r0),
        Arg::U(c0),
        u(g.k),
        u(g.pcols),
        Arg::L(g.patches as u64),
        u(g.leaves),
        Arg::P(leaves),
    ];
    co.run("ec_leaf", g.mats * pairs * g.leaves * 4, BLOCK, &mut a)?;
    let mut a = [
        Arg::P(leaves),
        Arg::P(gram),
        Arg::L(g.mats as u64),
        u(g.u),
        u(g.leaves),
        Arg::D(g.patches as f64),
    ];
    co.run("cc_gram", g.mats * pairs, BLOCK, &mut a)?;
    co.l.zero(bufs.status, 4 * b)?;
    co.l.zero(keep, 4 * g.mats)?;
    let [rel, max_keep, ref_coil] = [p.params[12], p.params[13], p.params[14]];
    reduce(&co, &g, [gram, zs, rs, sh, keep, bufs.status])?;
    #[cfg(feature = "ec-profile")]
    let prof = rs + (g.mats * (g.u * g.u + (10 + 6 * LU_CHUNK) * g.u) * 8) as u64;
    #[cfg(feature = "ec-profile")]
    co.l.zero(prof, g.mats * PROF * 8)?;
    let mut a = [
        Arg::P(zs),
        Arg::P(rs),
        u(g.c),
        u(g.k),
        Arg::D(rel),
        Arg::U(max_keep as u32),
        Arg::P(keep),
        #[cfg(feature = "ec-profile")]
        Arg::P(prof),
    ];
    co.l.run("ec_calib", (g.mats as u32, 1), CALIB_THREADS, &mut a)?;
    let (mats, uu) = (Arg::L(g.mats as u64), u(g.u));
    let gw = back_group(g.mats, g.u);
    let mut a = [Arg::P(zs), Arg::P(rs), Arg::P(keep), uu, u(gw), mats];
    co.run("ec_back", g.mats * g.u.div_ceil(gw) * 32, BLOCK, &mut a)?;
    let mut a = [Arg::P(gram), Arg::P(zs), Arg::P(keep), uu, mats];
    co.run("ec_proj", g.mats * g.u * g.u, BLOCK, &mut a)?;
    let total = g.span * g.span * g.c * g.c;
    let mut a = [Arg::P(gram), Arg::P(r), Arg::P(keep), u(g.c), u(g.k), mats];
    co.run("ec_corr", g.mats * total, BLOCK, &mut a)?;
    #[cfg(feature = "ec-profile")]
    report(&co, prof, g.mats, g.c)?;
    let s2 = g.span * g.c * g.c;
    let mut a = [
        Arg::P(r),
        Arg::P(table),
        Arg::P(rows),
        Arg::L(g.mats as u64),
        u(g.h),
        u(g.span),
        u(g.c),
    ];
    co.run("ec_rows", g.mats * g.h * s2, BLOCK, &mut a)?;
    let wx = table + (g.h * g.span * 16) as u64;
    let maps = bufs.outputs[0];
    // The raw maps' subspace outputs follow the stage's three; the stage has none.
    let subspace = |i: usize| bufs.outputs.get(3 + i).copied().unwrap_or(0);
    let mut a = [
        Arg::P(rows),
        Arg::P(wx),
        Arg::L(g.mats as u64),
        u(g.h),
        u(g.w),
        u(g.d),
        u(g.span),
        u(g.c),
        Arg::D(p.params[10]),
        Arg::U(u32::from(wide)),
        Arg::P(maps),
        Arg::P(pz),
        Arg::P(pr),
        Arg::L(g.nt as u64),
        Arg::P(bufs.status),
        Arg::U(ref_coil as u32),
        Arg::P(subspace(0)),
        Arg::P(subspace(1)),
        Arg::P(subspace(2)),
    ];
    co.run("ec_pixel", g.nt, 128, &mut a)?;
    let n = g.mats * g.c * g.h * g.w;
    let abs = if wide { "wh_abs_c16" } else { "wh_abs_c8" };
    co.run(
        abs,
        n,
        BLOCK,
        &mut [Arg::P(maps), Arg::P(bufs.outputs[1]), Arg::L(n as u64)],
    )?;
    let mut a = [
        Arg::P(x),
        Arg::U(kind),
        u(g.c),
        u(g.h),
        u(g.w),
        u(g.d),
        Arg::U(r0),
        Arg::U(p.params[7] as u32),
        Arg::U(c0),
        Arg::U(p.params[9] as u32),
        Arg::P(bufs.outputs[2]),
    ];
    co.l.run("ec_fraction", (b as u32, 1), BLOCK, &mut a)?;
    Ok(())
}

/// Vectors per ec_back warp: one while the grid has few warps (latency), up to 32 once
/// mats * u would oversubscribe it (throughput); the bits do not depend on it.
fn back_group(mats: usize, u: usize) -> usize {
    let mut gw = 1;
    while gw < 32 && mats * u / gw > 1024 {
        gw *= 2;
    }
    gw
}

/// The `ec-profile` build: ec_calib's clock64 per phase, summed over mats, to stderr.
#[cfg(feature = "ec-profile")]
fn report(co: &Coils, prof: u64, mats: usize, c: usize) -> Result<()> {
    let mut w = vec![0u64; mats * PROF];
    co.l.download(prof, &mut w)?;
    let mut sum = [0u64; PROF];
    for m in w.chunks_exact(PROF) {
        sum.iter_mut().zip(m).for_each(|(s, v)| *s += v);
    }
    let total: u64 = sum.iter().sum::<u64>().max(1);
    let names = ["bisect", "lu", "solve", "cgs", "scale", "tail"];
    let parts: Vec<String> = names
        .iter()
        .zip(sum)
        .map(|(n, v)| format!("{n} {v} ({:.1}%)", 100.0 * v as f64 / total as f64))
        .collect();
    eprintln!("ec-profile C={c} mats={mats}: {}", parts.join(", "));
    Ok(())
}

/// The Householder reduction of every mat's Gram (espirit_td.cu): the load, then per step k the
/// reflector (a block per mat), the row products (a thread per row), `up` (a thread per mat) and
/// the rank-2 update (a thread per element), all on the stream with no host sync.
/// `p`: `[gram, scratch, real scratch, scalars, keep, status]`.
fn reduce(co: &Coils, g: &G, p: [u64; 6]) -> Result<()> {
    let [gram, zs, rs, sh, keep, status] = p;
    let mats = Arg::L(g.mats as u64);
    let mut a = [
        Arg::P(gram),
        Arg::P(zs),
        u(g.u),
        mats,
        u(g.d),
        Arg::P(status),
        Arg::P(keep),
    ];
    co.run("ec_td_load", g.mats * g.u * g.u, BLOCK, &mut a)?;
    for k in 0..g.u.saturating_sub(2) {
        let (m, kk) = (g.u - k - 1, u(k));
        let mut a = [Arg::P(zs), Arg::P(rs), Arg::P(sh), Arg::P(keep), u(g.u), kk];
        co.l.run("ec_td_house", (g.mats as u32, 1), TD_THREADS, &mut a)?;
        let mut a = [Arg::P(zs), Arg::P(sh), Arg::P(keep), u(g.u), kk, mats];
        co.run("ec_td_matvec", g.mats * m, BLOCK, &mut a)?;
        let mut a = [Arg::P(zs), Arg::P(sh), Arg::P(keep), u(g.u), kk, mats];
        co.run("ec_td_up", g.mats, BLOCK, &mut a)?;
        let mut a = [
            Arg::P(zs),
            Arg::P(rs),
            Arg::P(sh),
            Arg::P(keep),
            u(g.u),
            kk,
            mats,
        ];
        co.run("ec_td_update", g.mats * (m * m + 2 * m), BLOCK, &mut a)?;
    }
    Ok(())
}
