//! `coils::csm_rss` and the calibrated finish on the device: the coil images as the power iteration
//! makes them (`images`, with the Hann window over the kept block), then one kernel that divides by
//! the coil RSS and normalises to unit RSS (`rss_maps`). Nothing crosses to the host and nothing
//! synchronises.

use super::{Fold, MODULE, fits, images, layout, u};
use crate::backend::cuda::runtime::common::grid_stride;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::coils::csm_rss::RSS_EPS;
use crate::coils::power_iter::check_shape;
use crate::core::error::Result;

/// Workspace bytes of the rss maps of complex64 `shape` k-space on `device`.
pub fn workspace(shape: [usize; 4], device: i32, stream: u64) -> Result<usize> {
    check_shape(shape)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape, 0).map(|y| y.1)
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
    check_shape(shape)?;
    let [b, c, h, w] = shape;
    let l = Launch::new(&MODULE, device, stream)?;
    let (fft_at, bytes) = layout(&l, device, shape, 0)?;
    fits(work, bytes)?;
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
