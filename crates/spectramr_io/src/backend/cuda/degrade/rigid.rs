//! D6 `rigid_motion` on the device, and the measured route of its rotation path's column DFT.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::ops::u;
use crate::backend::cuda::degrade::{Call, Dev, Outcome};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::runtime::{cublas, plan};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::Ctx;
use crate::degrade::kspace::centred_freqs;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::warp::{RigidMotion, RigidPlan, affine_base, rigid_plan};

type Opts<'a> = &'a [(String, Meta)];
/// The twiddle table's offset in the host table and the `(r0, r1, pose)` runs.
type Tw<'a> = (usize, &'a [(usize, usize, usize)]);

/// Which kernel takes the column DFT of the rotation path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// `st_rigid_cols`: render and DFT fused in one kernel.
    Fused,
    /// `st_rigid_render` per pose + cuBLAS CGEMM.
    Gemm,
}

/// The static route, measured on P100 (lane L8, `ROUTE_EVIDENCE`): CGEMM where it won by at least
/// 10% in every job (15x640x368: 5.20-5.52 vs 6.21-6.24 ms), the fused kernel otherwise (it won
/// at 16x320x320, B = 1 and 4, and 8x256x256 by 11-31%: the per-pose render costs as much as
/// the GEMM there, and the fused kernel never stores it).
pub fn route(shape: [usize; 4]) -> Route {
    let [_, _, h, _] = shape;
    if h >= GEMM_MIN_H {
        Route::Gemm
    } else {
        Route::Fused
    }
}

/// Fewest phase-encode lines (the GEMM's inner dimension) at which CGEMM is taken.
pub const GEMM_MIN_H: usize = 640;
pub const ROUTE_EVIDENCE: &str = "P100 jobs 18247552, 18247626 (2026-12-11)";

impl Route {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fused => "fused st_rigid_cols",
            Self::Gemm => "render + cuBLAS CGEMM",
        }
    }
}

/// The rotation path's region: the row FFT's work area, the `h x h` DFT matrix and the cuBLAS
/// work area, at these offsets, and its end.
fn region(shape: [usize; 4], l: &Launch, ord: i32) -> Result<(usize, usize, usize, usize)> {
    let [b, c, h, w] = shape;
    let fft = plan::work_bytes_n(l, ord, &[w], b * c * h)?;
    let f_at = fft.div_ceil(256) * 256;
    let ws_at = (f_at + 8 * h * h).div_ceil(256) * 256;
    Ok((fft, f_at, ws_at, ws_at + cublas::WORK_BYTES))
}

/// The row FFT that completes either path's column DFTs (`b c h` transforms of length `w`).
fn row_fft(dev: &Dev, buf: u64) -> Result<()> {
    let [b, c, h, w] = dev.shape;
    let ws = (
        dev.at(dev.lay.extra),
        region(dev.shape, &dev.l, dev.ordinal)?.0,
    );
    plan::fftn(&dev.l, dev.ordinal, &[w], b * c * h, (buf, buf), ws, false)
}

pub(super) fn rigid_extra(call: &Call, _: Opts, l: &Launch, ws: &WsCtx) -> Result<usize> {
    Ok(region(call.shape, l, ws.ordinal)?.3)
}

/// D6 `rigid_motion`: with rotation, each run of lines' column DFT from its own pose by the
/// shape's [`route`], completed by one row FFT; without, one 2-D FFT. The lines are then
/// gathered with their translation ramp, and the inverse runs in place.
pub(super) fn rigid(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    rigid_with(
        dev,
        ctx,
        &bind(&RigidMotion::SPEC, opts, RigidMotion::read)?,
        0.1,
        io,
    )
}

/// [`rigid`] with bound options and `max_rotation`'s default scale (the twin's `motion`).
pub(super) fn rigid_with(
    dev: &Dev,
    ctx: &Ctx,
    o: &RigidMotion,
    rotation_scale: f64,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let Some(RigidPlan {
        d,
        per,
        mt,
        mr,
        rotate,
        lines,
    }) = rigid_plan(o, ctx, rotation_scale)?
    else {
        return Ok(Outcome::Unchanged);
    };
    let [b, c, h, w] = dev.shape;
    let np = h.min(8);
    let mut tab = affine_base(w);
    tab.extend(affine_base(h));
    tab.extend(centred_freqs(w));
    tab.extend(centred_freqs(h));
    for s in 0..b {
        for p in 0..np {
            let a = d[s * per + 2 * h + p] * mr;
            tab.extend([a.cos(), a.sin()]);
        }
    }
    tab.extend(&d);
    let mut runs = Vec::new();
    if rotate {
        // `lines` is non-decreasing, so each pose owns one run of lines.
        let mut r0 = 0;
        while r0 < h {
            let p = lines[r0];
            let r1 = r0 + lines[r0..].iter().take_while(|&&q| q == p).count();
            runs.push((r0, r1, p));
            r0 = r1;
        }
    }
    tab.resize(tab.len().next_multiple_of(2), 0.0);
    let tw_at = tab.len();
    for j in 0..h {
        let a = std::f64::consts::TAU * j as f64 / h as f64;
        tab.extend([a.cos() as f32, -a.sin() as f32]);
    }
    let gemm = rotate && route(dev.shape) == Route::Gemm;
    let runs_at = tab.len();
    if rotate && !gemm {
        tab.extend(
            runs.iter()
                .flat_map(|&(r0, r1, p)| [r0 as f32, r1 as f32, p as f32]),
        );
    }
    let t = dev.table(&tab)?;
    let buf = dev.at(dev.lay.buf);
    // Both orthonormal scales fold into the gather; the inverse then runs in place on `out`.
    let s = dev.ortho() * dev.ortho();
    let gather = |r0: usize, r1: usize| -> Result<()> {
        let mut a = [
            Arg::P(buf),
            Arg::P(out),
            Arg::P(t),
            u(b),
            u(c),
            u(h),
            u(w),
            u(np),
            u(per),
            u(r0),
            u(r1),
            Arg::F(mt),
            Arg::F(s),
            Arg::U(rotate.into()),
            Arg::U(gemm.into()),
        ];
        dev.run("st_rigid_gather", b * c * (r1 - r0) * w, &mut a)
    };
    if rotate {
        if gemm {
            cols_gemm(dev, (x, out, buf), t, (tw_at, &runs))?;
        } else {
            cols_fused(dev, (x, buf), t, (tw_at, runs_at, runs.len()))?;
        }
    } else {
        dev.fft(x, buf, false)?;
    }
    gather(0, h)?;
    dev.fft(out, out, true)?;
    Ok(Outcome::Computed)
}

/// The fused path: `st_rigid_cols` takes each run of lines' column DFT from its pose rendered on
/// the fly, then one row FFT.
fn cols_fused(dev: &Dev, (x, buf): (u64, u64), t: u64, at: (usize, usize, usize)) -> Result<()> {
    let [b, c, h, w] = dev.shape;
    let (tw_at, runs_at, n_runs) = at;
    let tiles = w.div_ceil(32);
    let mut a = [
        Arg::P(x),
        Arg::P(buf),
        Arg::P(t),
        Arg::P(t + 4 * tw_at as u64),
        Arg::P(t + 4 * runs_at as u64),
        u(c),
        u(h),
        u(w),
        u(h.min(8)),
    ];
    let grid = u32::try_from(b * c * tiles)
        .map_err(|_| Error::Unsupported(format!("{} column tiles", b * c * tiles)))?;
    dev.l
        .run("st_rigid_cols", (grid, n_runs as u32), 128, &mut a)?;
    row_fft(dev, buf)
}

/// The GEMM path: each pose rendered in FFT order into `out` (free until the gather), its run of
/// lines' column DFT one cuBLAS CGEMM `F[rows] . render` with every plane side by side, then one
/// row FFT.
fn cols_gemm(dev: &Dev, (x, out, buf): (u64, u64, u64), t: u64, (tw_at, runs): Tw) -> Result<()> {
    let [b, c, h, w] = dev.shape;
    let np = h.min(8);
    let (_, f_at, ws_at, _) = region(dev.shape, &dev.l, dev.ordinal)?;
    let (ex, planes) = (dev.at(dev.lay.extra), b * c);
    let f = ex + f_at as u64;
    let mut a = [Arg::P(t + 4 * tw_at as u64), Arg::P(f), u(h)];
    dev.run("st_dft_matrix", h * h, &mut a)?;
    let row = planes * w;
    for &(r0, r1, pose) in runs {
        let mut a = [
            Arg::P(x),
            Arg::P(out),
            Arg::P(t),
            u(b),
            u(c),
            u(h),
            u(w),
            u(np),
            u(pose),
        ];
        let rows = u32::try_from(planes * h)
            .map_err(|_| Error::Unsupported(format!("{} render rows", planes * h)))?;
        // 64-thread rows: whole warps at the common widths (256, 320, 384).
        let grid = (w.div_ceil(64) as u32, rows.min(65_535));
        dev.l.run("st_rigid_render", grid, 64, &mut a)?;
        // Output rows sh(ky) of the run: contiguous modulo h, so at most two GEMMs.
        let i0 = (r0 + h.div_ceil(2)) % h;
        let n = r1 - r0;
        let first = n.min(h - i0);
        for (iy, m) in [(i0, first), (0, n - first)] {
            if m == 0 {
                continue;
            }
            cublas::cgemm(
                &dev.l,
                dev.ordinal,
                (row, m, h),
                (out, row),
                (f + 8 * (iy * h) as u64, h),
                (buf + 8 * (iy * row) as u64, row),
                ex + ws_at as u64,
            )?;
        }
    }
    row_fft(dev, buf)
}
