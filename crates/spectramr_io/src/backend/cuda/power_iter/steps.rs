//! The device half of `coils::power_iter` after the inverse FFT: the covariance and reference of
//! every slice, then chunk by chunk the covariance planes, the box and the steps
//! (`power_steps.cu`). A chunk is as many whole slices as [`PLANE_BYTES`] holds, or a band of rows
//! of one slice where a slice alone is larger; the maps do not depend on the chunks.

use super::Fold;
use crate::backend::cuda::runtime::common::{BLOCK, aligned, blocks_1d, grid_stride, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::coils::power_iter::{BLIND, PowerIter, REF_STEPS, reach};
use crate::core::error::{Error, Result};

/// The bytes the two sets of covariance planes aim at. A band is never lower than the window, so
/// very many coils take more.
const PLANE_BYTES: usize = 256 << 20;

/// The step kernels: `(most coils, pixels per block, name)`.
const KERNELS: [(usize, u32, &str); 6] = [
    (4, 256, "pi_steps_4"),
    (8, 128, "pi_steps_8"),
    (16, 64, "pi_steps_16"),
    (32, 32, "pi_steps_32"),
    (64, 32, "pi_steps_64"),
    (128, 16, "pi_steps_128"),
];

fn kernel(c: usize) -> Result<(u32, &'static str)> {
    KERNELS
        .iter()
        .find(|k| c <= k.0)
        .map(|k| (k.1, k.2))
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "the CUDA power iteration takes at most 128 coils, got {c}; the host takes any"
            ))
        })
}

/// `(slices, rows)` of a chunk.
pub(super) fn chunk([b, c, h, w]: [usize; 4], k: usize) -> (usize, usize) {
    let row = 2 * c * c * w * 4;
    let held = PLANE_BYTES / row;
    if held >= h {
        return ((held / h).min(b), h);
    }
    (1, held.saturating_sub(k - 1).max(k).min(h))
}

/// Byte offsets into the steps' part of the workspace, each 256-aligned, and its size.
pub(super) struct Room {
    gram: usize,
    r: usize,
    w: usize,
    refs: usize,
    fa: usize,
    fb: usize,
    pub bytes: usize,
}

pub(super) fn room(shape: [usize; 4], k: usize) -> Result<Room> {
    let [b, c, h, w] = shape;
    kernel(c)?;
    let (slices, rows) = chunk(shape, k);
    let planes = slices * c * c * h.min(rows + k - 1) * w * 4;
    let mut at = 0usize;
    let mut take = |n: usize| {
        let o = at;
        at += aligned(n);
        o
    };
    Ok(Room {
        gram: take(b * c * c * 8),
        r: take(b * c * 16),
        w: take(b * c * 16),
        refs: take(b * (c + 1) * 8),
        fa: take(planes),
        fb: take(planes),
        bytes: at,
    })
}

/// The maps into `out` from the inverse FFT at `img` (unshifted, unscaled), over [`room`] at `work`.
pub(super) fn run(
    l: &Launch,
    (img, out, work): (u64, u64, u64),
    shape: [usize; 4],
    p: &PowerIter,
    fold: &Fold,
) -> Result<()> {
    let [b, c, h, w] = shape;
    let (lanes, name) = kernel(c)?;
    let m = room(shape, p.kernel_size)?;
    let at = |o: usize| Arg::P(work + o as u64);
    let scale = Arg::F((1.0 / ((h * w) as f64).sqrt()) as f32);
    let (ac, ah, aw) = (u(c), u(h), u(w));
    let grid = |n: usize| {
        u32::try_from(n)
            .map(|n| (n, 1))
            .map_err(|_| Error::Unsupported(format!("{n} covariance entries exceed one launch")))
    };
    let mut a = [
        Arg::P(img),
        at(m.gram),
        u(b),
        ac,
        Arg::L((h * w) as u64),
        scale,
    ];
    l.run("pi_gram", grid(b * (c * (c + 1) / 2))?, BLOCK, &mut a)?;
    let steps = Arg::U(REF_STEPS as u32);
    let mut a = [at(m.gram), at(m.r), at(m.w), at(m.refs), u(b), ac, steps];
    l.run("pi_reference", grid(b)?, 32, &mut a)?;
    let (slices, rows) = chunk(shape, p.kernel_size);
    for b0 in (0..b).step_by(slices) {
        let slices = slices.min(b - b0);
        for y0 in (0..h).step_by(rows) {
            let band = y0..h.min(y0 + rows);
            let wide = reach(&band, h, p.kernel_size);
            let (held, planes) = (wide.len(), slices * c * c);
            let mut a = [
                Arg::P(img),
                at(m.refs),
                at(m.fa),
                u(b0),
                u(slices),
                ac,
                ah,
                aw,
                u(wide.start),
                u(held),
                scale,
            ];
            l.run("pi_products", grid_stride(slices * held * w), BLOCK, &mut a)?;
            for (src, dst, axis) in [(m.fa, m.fb, 2), (m.fb, m.fa, 1)] {
                let mut a = [
                    at(src),
                    at(dst),
                    u(planes),
                    u(held),
                    aw,
                    Arg::U(axis),
                    u(p.kernel_size),
                    Arg::D(1.0 / p.kernel_size as f64),
                ];
                l.run("pi_corr", grid_stride(planes * held * w), BLOCK, &mut a)?;
            }
            let mut a = [
                at(m.fa),
                at(m.refs),
                Arg::P(out),
                u(b0),
                u(slices),
                ac,
                ah,
                aw,
                u(y0),
                u(band.len()),
                u(y0 - wide.start),
                u(held),
                u(p.num_iter),
                Arg::F(BLIND as f32),
                Arg::U(u32::from(fold.rss_eps.is_some())),
                Arg::F(fold.rss_eps.unwrap_or(0.0)),
            ];
            let pixels = (slices * band.len() * w) as u64;
            l.run(name, (blocks_1d(pixels, lanes, 1 << 20), 1), lanes, &mut a)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PLANE_BYTES, chunk, room};

    #[test]
    fn chunks_hold_whole_slices_or_bands_within_the_budget() {
        assert_eq!(chunk([4, 4, 256, 256], 7), (4, 256));
        let (slices, rows) = chunk([64, 16, 320, 320], 12);
        assert!(slices == 1 && rows == 320);
        let shape = [16, 20, 320, 320];
        let (slices, rows) = chunk(shape, 12);
        assert!(slices == 1 && (12..320).contains(&rows));
        assert!(room(shape, 12).unwrap().bytes < PLANE_BYTES + (1 << 20));
        // many coils: the band stays as high as the window
        assert_eq!(chunk([1, 128, 320, 320], 12), (1, 12));
        assert_eq!(chunk([1, 128, 8, 320], 31), (1, 8));
        assert!(room([1, 129, 8, 8], 3).is_err());
    }
}
