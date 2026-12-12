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
/// complex, pixel real.
fn sizes(g: &G, table: usize) -> [usize; 10] {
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
    ]
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    let g = dims(p, call)?;
    let n: usize = sizes(&g, p.tables.len()).iter().sum();
    #[cfg(feature = "ec-cusolver")]
    if super::espirit_cs::variant()?.is_some() {
        return Ok(n + super::espirit_cs::extra_bytes(g.mats, g.u));
    }
    Ok(n)
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let co = Coils::new(dev)?;
    let g = dims(p, call)?;
    let b = g.mats / g.d;
    let sz = sizes(&g, p.tables.len());
    let mut at = [0u64; 10];
    let mut off = 0;
    for (i, s) in sz.iter().enumerate() {
        at[i] = dev.at(off);
        off += s;
    }
    let [leaves, gram, zs, rs, r, rows, table, keep, pz, pr] = at;
    #[cfg(feature = "ec-cusolver")]
    let extra = dev.at(off);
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
    co.run("ec_leaf", g.mats * pairs * g.leaves, BLOCK, &mut a)?;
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
    let rel = 0.02f64 * 0.02f64;
    #[cfg(feature = "ec-profile")]
    let prof = rs + (g.mats * (g.u * g.u + (10 + 6 * LU_CHUNK) * g.u) * 8) as u64;
    #[cfg(feature = "ec-profile")]
    co.l.zero(prof, g.mats * PROF * 8)?;
    let mut a = [
        Arg::P(gram),
        Arg::P(r),
        Arg::P(zs),
        Arg::P(rs),
        u(g.c),
        u(g.k),
        Arg::D(rel),
        u(g.d),
        Arg::P(bufs.status),
        Arg::P(keep),
        #[cfg(feature = "ec-profile")]
        Arg::P(prof),
    ];
    #[cfg(feature = "ec-cusolver")]
    let cs = super::espirit_cs::variant()?;
    #[cfg(feature = "ec-cusolver")]
    if let Some(kind) = cs {
        let cb = super::espirit_cs::Calib {
            kind,
            mats: g.mats,
            c: g.c,
            k: g.k,
            d: g.d,
            rel,
        };
        let ptrs = [gram, r, zs, rs, bufs.status, keep, extra];
        super::espirit_cs::calib(&co, dev.ordinal, &cb, ptrs)?;
    } else {
        co.l.run("ec_calib", (g.mats as u32, 1), CALIB_THREADS, &mut a)?;
    }
    #[cfg(not(feature = "ec-cusolver"))]
    co.l.run("ec_calib", (g.mats as u32, 1), CALIB_THREADS, &mut a)?;
    #[cfg(feature = "ec-cusolver")]
    {
        let stride = g.u * g.u + (10 + 6 * LU_CHUNK) * g.u;
        super::espirit_cs::dump(&co, cs, g.mats, g.c, g.u, rs, keep, stride)?;
    }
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
    let names = [
        "tridiag+bisect",
        "lu",
        "solve",
        "cgs",
        "scale",
        "back+proj+corr",
    ];
    let parts: Vec<String> = names
        .iter()
        .zip(sum)
        .map(|(n, v)| format!("{n} {v} ({:.1}%)", 100.0 * v as f64 / total as f64))
        .collect();
    eprintln!("ec-profile C={c} mats={mats}: {}", parts.join(", "));
    Ok(())
}
