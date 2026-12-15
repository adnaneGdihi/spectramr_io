//! `coils::csm_rss` and the calibrated finish on the device: the k-space loaded (decompressed when
//! log-scaled) and inverse-transformed by the power iteration's `pi_load` and cuFFT plan, the crop
//! maps over their coil RSS (`rss_crop`), the bilinear resize back to `(H, W)` (`rss_up`, torch's
//! CPU contraction per component) and the unit-RSS normalisation (`pi_unit_rss`). Nothing crosses
//! to the host and nothing synchronises.

use super::{MODULE, blocks};
use crate::backend::cuda::runtime::common::{aligned, u_checked};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::coils::calibrated::{Calibrated, LOG_CEILING, LOG_EPS};
use crate::coils::csm_rss::{RSS_EPS, rss_crop};
use crate::core::error::{Error, Result};

/// Byte offsets of the coil images, the crop maps and the cuFFT work area, and the total.
fn layout(l: &Launch, device: i32, [b, c, h, w]: [usize; 4]) -> Result<(usize, usize, usize)> {
    let (rows, cols) = rss_crop(h, w)?;
    let img = aligned(b * c * h * w * 8);
    let crop = aligned(b * c * rows.len() * cols.len() * 8);
    let fft = aligned(plan::work_bytes(l, device, h, w, b * c)?);
    Ok((img, img + crop, img + crop + fft))
}

fn checked([b, c, h, w]: [usize; 4]) -> Result<()> {
    if [b, c, h, w].contains(&0) {
        return Err(Error::Value(format!(
            "rss maps need a non-empty (B, C, H, W) k-space, got {:?}",
            [b, c, h, w]
        )));
    }
    for v in [b, c, h, w, b * c * h * w] {
        u_checked(v)?;
    }
    Ok(())
}

/// Workspace bytes of the rss maps of complex64 `shape` k-space on `device`.
pub fn workspace(shape: [usize; 4], device: i32, stream: u64) -> Result<usize> {
    checked(shape)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape).map(|y| y.2)
}

/// The calibrated rss maps of the device k-space at `kspace` into `out` (same shape), on
/// `device`'s `stream`, over a 256-aligned workspace of at least [`workspace`] bytes.
pub fn rss_device(
    (kspace, out): (u64, u64),
    shape: [usize; 4],
    cal: &Calibrated,
    (device, stream): (i32, u64),
    work: (u64, usize),
) -> Result<()> {
    checked(shape)?;
    let [b, c, h, w] = shape;
    let l = Launch::new(&MODULE, device, stream)?;
    let (crop_at, fft_at, bytes) = layout(&l, device, shape)?;
    if work.1 < bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "rss workspace of {} bytes at {:#x}, the maps need {bytes} bytes 256-aligned",
            work.1, work.0
        )));
    }
    let (rows, cols) = rss_crop(h, w)?;
    let (img, crop) = (work.0, work.0 + crop_at as u64);
    let n = b * c * h * w;
    let [ab, ac, ah, aw] = [u_checked(b)?, u_checked(c)?, u_checked(h)?, u_checked(w)?];
    let mut a = [
        Arg::P(kspace),
        Arg::P(img),
        ah,
        aw,
        Arg::L(n as u64),
        u_checked(0)?,
        ah,
        u_checked(0)?,
        aw,
        Arg::U(u32::from(cal.log_scaled)),
        Arg::F(LOG_EPS as f32),
        Arg::F(LOG_CEILING as f32),
    ];
    l.run("pi_load", blocks(n), 256, &mut a)?;
    let fft = (work.0 + fft_at as u64, work.1 - fft_at);
    plan::fft2(&l, device, (h, w), b * c, img, img, fft, true)?;
    let (ch, cw) = (u_checked(rows.len())?, u_checked(cols.len())?);
    let scale = Arg::F((1.0 / ((h * w) as f64).sqrt()) as f32);
    let mut a = [
        Arg::P(img),
        Arg::P(crop),
        ab,
        ac,
        ah,
        aw,
        u_checked(rows.start)?,
        u_checked(cols.start)?,
        ch,
        cw,
        scale,
        Arg::F(RSS_EPS as f32),
    ];
    l.run("rss_crop", blocks(b * rows.len() * cols.len()), 256, &mut a)?;
    let mut a = [Arg::P(crop), Arg::P(out), u_checked(b * c)?, ch, cw, ah, aw];
    l.run("rss_up", blocks(n), 256, &mut a)?;
    let mut a = [
        Arg::P(out),
        ab,
        ac,
        Arg::L((h * w) as u64),
        Arg::F(cal.eps as f32),
    ];
    l.run("pi_unit_rss", blocks(b * h * w), 256, &mut a)
}
