//! Power-iteration coil maps on CUDA tensors (`--features cuda`): `coils::power_iter` as NVRTC
//! kernels (`power_iter.cu`) and one batched cuFFT, enqueued on torch's stream over a workspace
//! torch owns. complex64 only (cuFFT here is C2C single precision).
//!
//! On the device, in order: the k-space ifftshifted into the workspace and inverse-transformed in
//! place over all `B C` planes; the first inner product with the start `v0` (a device tensor, the
//! host's [`start`](crate::coils::power_iter::start) uploaded by the caller); per iteration the box
//! along the columns then the rows of the two-plane field (float64 sums, as the host) and one fused
//! per-pixel step; the maps written by the last step. The image is never unshifted: every read of
//! a coil image indexes the transform at its fftshifted position and applies the orthonormal scale.
//!
//! Nothing crosses to the host and nothing synchronises: no download, no upload, no allocation.
//! Each per-pixel kernel mirrors the host's arithmetic exactly, so the device maps differ from the
//! host's only through cuFFT's rounding of the coil images.
//!
//! The calibrated path (`coils::calibrated`) adds no pass: the ACS confinement and the log
//! decompression happen in the load kernel, the unit-RSS normalisation in the last step's.

use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::coils::calibrated::{Calibrated, LOG_CEILING, LOG_EPS, Method};
use crate::coils::power_iter::{EPS, PowerIter, check};
use crate::core::error::{Error, Result};
use std::ops::Range;

mod rss;

pub(super) static MODULE: Module = Module {
    name: "power_iter.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("power_iter.cu")
    ),
    kernels: &[
        "pi_load",
        "pi_first",
        "pi_corr",
        "pi_step",
        "pi_final",
        "pi_start_maps",
        "pi_unit_rss",
        "rss_crop",
        "rss_up",
    ],
};

pub(super) fn aligned(b: usize) -> usize {
    b.div_ceil(256) * 256
}

/// Byte offsets into the caller's workspace, each 256-aligned.
#[derive(Clone, Copy, Debug)]
struct Layout {
    img: usize,
    fa: usize,
    fb: usize,
    fft: usize,
    bytes: usize,
}

fn layout(l: &Launch, device: i32, [b, c, h, w]: [usize; 4]) -> Result<Layout> {
    let mut at = 0usize;
    let mut take = |n: usize| {
        let o = at;
        at += aligned(n);
        o
    };
    let img = take(b * c * h * w * 8);
    let fa = take(2 * b * h * w * 4);
    let fb = take(2 * b * h * w * 4);
    let fft = take(plan::work_bytes(l, device, h, w, b * c)?);
    Ok(Layout {
        img,
        fa,
        fb,
        fft,
        bytes: at,
    })
}

pub(super) fn u(v: usize) -> Result<Arg> {
    u32::try_from(v)
        .map(Arg::U)
        .map_err(|_| Error::Unsupported(format!("{v} exceeds a 32-bit kernel argument")))
}

pub(super) fn blocks(total: usize) -> (u32, u32) {
    ((total.div_ceil(256)).clamp(1, 1 << 20) as u32, 1)
}

fn checked(shape: [usize; 4], p: &PowerIter) -> Result<()> {
    check(shape, p)?;
    let [b, c, h, w] = shape;
    for v in [b * c, h * w, 2 * b] {
        u(v)?;
    }
    Ok(())
}

/// Workspace bytes of the maps of complex64 `(B, C, H, W)` k-space on `device`.
pub fn workspace(shape: [usize; 4], device: i32, stream: u64) -> Result<usize> {
    checked(
        shape,
        &PowerIter {
            kernel_size: 1,
            num_iter: 1,
        },
    )?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape).map(|y| y.bytes)
}

/// What the calibrated path folds into the load and final kernels: the kept ACS block, the log
/// decompression and the unit-RSS floor. [`Fold::none`] is the plain power iteration.
struct Fold {
    rows: Range<usize>,
    cols: Range<usize>,
    log: bool,
    rss_eps: Option<f32>,
}

impl Fold {
    fn none(h: usize, w: usize) -> Self {
        Fold {
            rows: 0..h,
            cols: 0..w,
            log: false,
            rss_eps: None,
        }
    }
}

/// The maps of the complex64 `(B, C, H, W)` device k-space at `kspace` into `out` (same shape)
/// from the start at `v0` (`(B, H, W, C)`), on `device`'s `stream`. `work` is a workspace of at
/// least [`workspace`] bytes, 256-aligned; `out` must not overlap `kspace` or `v0`.
pub fn power_iter_device(
    ptrs: (u64, u64, u64),
    shape: [usize; 4],
    p: &PowerIter,
    dev: (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    run(ptrs, shape, p, &Fold::none(shape[2], shape[3]), dev, work)
}

/// Workspace bytes of `cal.method`'s calibrated maps of complex64 `shape` k-space.
pub fn calibrated_workspace(
    shape: [usize; 4],
    cal: &Calibrated,
    device: i32,
    stream: u64,
) -> Result<usize> {
    match cal.method {
        Method::PowerIter => workspace(shape, device, stream),
        Method::Rss => rss::workspace(shape, device, stream),
        Method::Espirit => Err(espirit_refusal()),
    }
}

fn espirit_refusal() -> Error {
    Error::Unsupported(
        "calibrated ESPIRiT maps on CUDA: the device ESPIRiT stage lives on the GPU-lane branch \
         perf/l9e-gpu-coils, not yet in release/0.1, and is not copied here; run it on the host \
         (a CPU tensor) until that branch merges"
            .into(),
    )
}

/// `coils::calibrated` on the device; `ptrs` are `(kspace, start, out)` (the start read by
/// `power_iter` only). The power iteration folds the ACS confinement and the log decompression into
/// its load and the unit-RSS normalisation into its last step; rss is [`rss::rss_device`].
pub fn calibrated_device(
    ptrs: (u64, u64, u64),
    shape: [usize; 4],
    cal: &Calibrated,
    dev: (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    let (rows, cols) = cal.window(shape[2], shape[3])?;
    match cal.method {
        Method::PowerIter => {}
        Method::Rss => return rss::rss_device((ptrs.0, ptrs.2), shape, cal, dev, work),
        Method::Espirit => return Err(espirit_refusal()),
    }
    let fold = Fold {
        rows,
        cols,
        log: cal.log_scaled,
        rss_eps: Some(cal.eps as f32),
    };
    run(ptrs, shape, &cal.power_iter(), &fold, dev, work)
}

fn run(
    (kspace, v0, out): (u64, u64, u64),
    shape: [usize; 4],
    p: &PowerIter,
    fold: &Fold,
    (device, stream): (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    checked(shape, p)?;
    let [b, c, h, w] = shape;
    let (hw, n) = (h * w, b * c * h * w);
    let l = Launch::new(&MODULE, device, stream)?;
    if p.num_iter == 0 {
        let mut a = [Arg::P(v0), Arg::P(out), u(b)?, u(c)?, Arg::L(hw as u64)];
        return l.run("pi_start_maps", blocks(b * hw), 256, &mut a);
    }
    let y = layout(&l, device, shape)?;
    if work.1 < y.bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "power-iteration workspace of {} bytes at {:#x}, the maps need {} bytes 256-aligned",
            work.1, work.0, y.bytes
        )));
    }
    let at = |o: usize| work.0 + o as u64;
    let scale = Arg::F((1.0 / (hw as f64).sqrt()) as f32);
    let mut a = [
        Arg::P(kspace),
        Arg::P(at(y.img)),
        u(h)?,
        u(w)?,
        Arg::L(n as u64),
        u(fold.rows.start)?,
        u(fold.rows.end)?,
        u(fold.cols.start)?,
        u(fold.cols.end)?,
        Arg::U(u32::from(fold.log)),
        Arg::F(LOG_EPS as f32),
        Arg::F(LOG_CEILING as f32),
    ];
    l.run("pi_load", blocks(n), 256, &mut a)?;
    let fft = (at(y.fft), work.1 - y.fft);
    plan::fft2(&l, device, (h, w), b * c, at(y.img), at(y.img), fft, true)?;
    let [ab, ac, ah, aw] = [u(b)?, u(c)?, u(h)?, u(w)?];
    let mut a = [
        Arg::P(at(y.img)),
        Arg::P(v0),
        Arg::P(at(y.fa)),
        ab,
        ac,
        ah,
        aw,
        scale,
    ];
    l.run("pi_first", blocks(b * hw), 256, &mut a)?;
    let (wt, eps) = (Arg::D(1.0 / p.kernel_size as f64), Arg::F(EPS as f32));
    let (planes, ks) = (u(2 * b)?, u(p.kernel_size)?);
    for it in 0..p.num_iter {
        for (src, dst, axis) in [(y.fa, y.fb, 2), (y.fb, y.fa, 1)] {
            let mut a = [
                Arg::P(at(src)),
                Arg::P(at(dst)),
                planes,
                ah,
                aw,
                Arg::U(axis),
                ks,
                wt,
            ];
            l.run("pi_corr", blocks(2 * b * hw), 256, &mut a)?;
        }
        let (img, f) = (Arg::P(at(y.img)), Arg::P(at(y.fa)));
        if it + 1 < p.num_iter {
            let mut a = [img, f, ab, ac, ah, aw, scale, eps];
            l.run("pi_step", blocks(b * hw), 256, &mut a)?;
        } else {
            let rss = Arg::U(u32::from(fold.rss_eps.is_some()));
            let rss_eps = Arg::F(fold.rss_eps.unwrap_or(0.0));
            let mut a = [
                img,
                f,
                Arg::P(out),
                ab,
                ac,
                ah,
                aw,
                scale,
                eps,
                rss,
                rss_eps,
            ];
            l.run("pi_final", blocks(b * hw), 256, &mut a)?;
        }
    }
    Ok(())
}
