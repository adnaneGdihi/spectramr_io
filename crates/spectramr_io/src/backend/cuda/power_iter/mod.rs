//! Power-iteration coil maps on CUDA tensors (`--features cuda`): `coils::power_iter` as NVRTC
//! kernels (`power_iter.cu`) and one batched cuFFT, enqueued on torch's stream over a workspace
//! torch owns. complex64 only (cuFFT here is C2C single precision).
//!
//! On the device, in order: the k-space ifftshifted into the workspace and inverse-transformed in
//! place over all `B C` planes; the covariance of each slice and its reference; then chunk by chunk
//! the covariance planes, their box filter (float64 sums, as the host) and the power steps
//! ([`steps`], `power_steps.cu`). The image is never unshifted: every read of a coil image indexes
//! the transform at its fftshifted position and applies the orthonormal scale.
//!
//! Nothing crosses to the host and nothing synchronises: no download, no upload, no allocation.
//! Each per-pixel kernel mirrors the host's arithmetic exactly, so the device maps differ from the
//! host's only through cuFFT's rounding of the coil images and the order of the sums over a slice.
//!
//! The calibrated path (`coils::calibrated`) adds no pass: the ACS confinement and the log
//! decompression happen in the load kernel, the unit-RSS normalisation in the steps'.

use crate::backend::cuda::runtime::common::{aligned, grid_stride, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::coils::calibrated::{Calibrated, LOG_CEILING, LOG_EPS, Method};
use crate::coils::power_iter::{PowerIter, check};
use crate::core::error::{Error, Result};
use std::ops::Range;

mod espirit;
mod rss;
mod steps;

pub use espirit::{Raw, espirit_device, espirit_workspace};

pub(super) static MODULE: Module = Module {
    name: "power_iter.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("power_iter.cu"),
        include_str!("power_steps.cu")
    ),
    kernels: &[
        "pi_load",
        "pi_corr",
        "pi_gram",
        "pi_reference",
        "pi_products",
        "pi_steps_4",
        "pi_steps_8",
        "pi_steps_16",
        "pi_steps_32",
        "pi_steps_64",
        "pi_steps_128",
        "pi_unit_rss",
        "rss_maps",
    ],
};

/// The byte offset behind the coil images, where cuFFT's work area and then the `after` bytes of the
/// steps lie (the transform is done before the steps begin), and the total.
fn layout(
    l: &Launch,
    device: i32,
    [b, c, h, w]: [usize; 4],
    after: usize,
) -> Result<(usize, usize)> {
    let img = aligned(b * c * h * w * 8);
    let fft = aligned(plan::work_bytes(l, device, h, w, b * c)?);
    Ok((img, img + fft.max(after)))
}

/// Refuses a workspace `(address, bytes)` that cannot hold the `need` bytes of the maps.
fn fits((at, bytes): (u64, usize), need: usize) -> Result<()> {
    if bytes < need || !at.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "coil map workspace of {bytes} bytes at {at:#x}, the maps need {need} bytes 256-aligned"
        )));
    }
    Ok(())
}

/// Workspace bytes of the maps of complex64 `(B, C, H, W)` k-space on `device`.
pub fn workspace(shape: [usize; 4], kernel_size: usize, device: i32, stream: u64) -> Result<usize> {
    let p = PowerIter {
        kernel_size,
        num_iter: 1,
    };
    check(shape, &p)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape, steps::room(shape, kernel_size)?.bytes).map(|y| y.1)
}

/// What the calibrated path folds into the load and the steps: the kept ACS block, the log
/// decompression, the Hann window over the block (rss) and the unit-RSS floor. [`Fold::none`] is the
/// plain power iteration.
struct Fold {
    rows: Range<usize>,
    cols: Range<usize>,
    log: bool,
    taper: bool,
    rss_eps: Option<f32>,
}

impl Fold {
    fn none(h: usize, w: usize) -> Self {
        Fold {
            rows: 0..h,
            cols: 0..w,
            log: false,
            taper: false,
            rss_eps: None,
        }
    }
}

/// The maps of the complex64 `(B, C, H, W)` device k-space at `kspace` into `out` (same shape)
/// on `device`'s `stream`. `work` is a workspace of at least [`workspace`] bytes, 256-aligned;
/// `out` must not overlap `kspace`.
pub fn power_iter_device(
    ptrs: (u64, u64),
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
        Method::PowerIter => workspace(shape, cal.kernel_size, device, stream),
        Method::Rss => rss::workspace(shape, device, stream),
        Method::Espirit => Err(espirit_refusal()),
    }
}

fn espirit_refusal() -> Error {
    Error::Unsupported(
        "this entry has no CUDA ESPIRiT; call espirit_device (coils:espirit), which runs the \
         ESPIRiT stage's kernels"
            .into(),
    )
}

/// `coils::calibrated` on the device; `ptrs` are `(kspace, out)`. The ACS confinement and the log
/// decompression are folded into the load and the unit-RSS normalisation into the last step.
pub fn calibrated_device(
    ptrs: (u64, u64),
    shape: [usize; 4],
    cal: &Calibrated,
    dev: (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    let (rows, cols) = cal.window(shape[2], shape[3])?;
    let fold = Fold {
        rows,
        cols,
        log: cal.log_scaled,
        taper: cal.method == Method::Rss,
        rss_eps: Some(cal.eps as f32),
    };
    match cal.method {
        Method::PowerIter => run(ptrs, shape, &cal.power_iter(), &fold, dev, work),
        Method::Rss => rss::rss_device(ptrs, shape, &fold, dev, work),
        Method::Espirit => Err(espirit_refusal()),
    }
}

/// The coil images of the k-space at `kspace` into `img`, unscaled and unshifted (`xfirst`,
/// `xat`), under `fold`'s block, decompression and window; `fft` is cuFFT's work area.
fn images(
    l: &Launch,
    device: i32,
    (kspace, img): (u64, u64),
    [b, c, h, w]: [usize; 4],
    fold: &Fold,
    fft: (u64, usize),
) -> Result<()> {
    let n = b * c * h * w;
    let mut a = [
        Arg::P(kspace),
        Arg::P(img),
        u(h),
        u(w),
        Arg::L(n as u64),
        u(fold.rows.start),
        u(fold.rows.end),
        u(fold.cols.start),
        u(fold.cols.end),
        Arg::U(u32::from(fold.log)),
        Arg::U(u32::from(fold.taper)),
        Arg::F(LOG_EPS as f32),
        Arg::F(LOG_CEILING as f32),
    ];
    l.run("pi_load", grid_stride(n), 256, &mut a)?;
    plan::fft2(l, device, (h, w), b * c, img, img, fft, true)
}

fn run(
    (kspace, out): (u64, u64),
    shape: [usize; 4],
    p: &PowerIter,
    fold: &Fold,
    (device, stream): (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    check(shape, p)?;
    let l = Launch::new(&MODULE, device, stream)?;
    let (rest, bytes) = layout(&l, device, shape, steps::room(shape, p.kernel_size)?.bytes)?;
    fits(work, bytes)?;
    let rest = (work.0 + rest as u64, work.1 - rest);
    images(&l, device, (kspace, work.0), shape, fold, rest)?;
    steps::run(&l, (work.0, out, rest.0), shape, p, fold)
}
