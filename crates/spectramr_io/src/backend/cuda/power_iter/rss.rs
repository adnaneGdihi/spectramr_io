//! `coils::csm_rss` and the calibrated finish on the device: the coil images as the power iteration
//! makes them (`images`, with the Hann window over the kept block), then one kernel that divides by
//! the coil RSS and normalises to unit RSS (`rss_maps`). Nothing crosses to the host and nothing
//! synchronises.

use super::{Fold, MODULE, images, u};
use crate::backend::cuda::runtime::common::{aligned, grid_stride};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::coils::csm_rss::RSS_EPS;
use crate::core::error::{Error, Result};

/// The byte offset behind the coil images, where cuFFT's work area lies, and the total.
fn layout(l: &Launch, device: i32, [b, c, h, w]: [usize; 4]) -> Result<(usize, usize)> {
    let img = aligned(b * c * h * w * 8);
    Ok((
        img,
        img + aligned(plan::work_bytes(l, device, h, w, b * c)?),
    ))
}

fn checked(shape: [usize; 4]) -> Result<()> {
    if shape.contains(&0) {
        return Err(Error::Value(format!(
            "rss maps need a non-empty (B, C, H, W) k-space, got {shape:?}"
        )));
    }
    Ok(())
}

/// Workspace bytes of the rss maps of complex64 `shape` k-space on `device`.
pub fn workspace(shape: [usize; 4], device: i32, stream: u64) -> Result<usize> {
    checked(shape)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape).map(|y| y.1)
}

/// The calibrated rss maps of the device k-space at `kspace` into `out` (same shape), on
/// `device`'s `stream`, over a 256-aligned workspace of at least [`workspace`] bytes.
pub(super) fn rss_device(
    (kspace, out): (u64, u64),
    shape: [usize; 4],
    fold: &Fold,
    (device, stream): (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    checked(shape)?;
    let [b, c, h, w] = shape;
    let l = Launch::new(&MODULE, device, stream)?;
    let (fft_at, bytes) = layout(&l, device, shape)?;
    if work.1 < bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "rss workspace of {} bytes at {:#x}, the maps need {bytes} bytes 256-aligned",
            work.1, work.0
        )));
    }
    let fft = (work.0 + fft_at as u64, work.1 - fft_at);
    images(&l, device, (kspace, work.0), shape, fold, fft)?;
    let mut a = [
        Arg::P(work.0),
        Arg::P(out),
        u(b),
        u(c),
        u(h),
        u(w),
        Arg::F((1.0 / ((h * w) as f64).sqrt()) as f32),
        Arg::F(RSS_EPS as f32),
        Arg::F(fold.rss_eps.unwrap_or(0.0)),
    ];
    l.run("rss_maps", grid_stride(b * h * w), 256, &mut a)
}
