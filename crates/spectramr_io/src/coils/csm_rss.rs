//! `coil_sensitivity.estimate_csm_rss(kspace, C)` as `estimate_smaps` calls it (the default
//! `kernel_size = 7`): the coil images of the centred crop of side `cal = min(4 k, min(H, W) // 2)`,
//! each divided by the crop's coil RSS plus 1e-8, then bilinearly resized (`align_corners=False`,
//! real and imaginary parts separately) back to `(H, W)`.
//!
//! Every step is an existing kernel: `kernels::fft::fft2c_into` (inverse), `math::reduce::rss_threads`
//! (bitwise torch's coil sum), `Elem::over` (torch's complex-by-real divide) and
//! `kernels::interp::bilinear::bilinear` (bitwise torch's CPU kernel per plane). The crop follows the
//! owner's slice `[c - cal // 2, c + cal // 2)`, so an odd `cal` keeps `cal - 1` lines.
//! Peak memory: the coil images, the crop maps and their two resized planes.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Dir, FftReal, fft2c_into};
use super::super::kernels::interp::bilinear::{Lerp, bilinear};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::reduce::rss_threads;
use num_complex::Complex;
use std::ops::Range;

/// `estimate_csm_rss`'s `kernel_size` default (`estimate_smaps` passes none) and its floor.
pub const RSS_KERNEL: usize = 7;
pub const RSS_EPS: f64 = 1e-8;

/// The owner's crop of an `h x w` grid; refuses a grid whose crop is empty (`min(h, w) < 4`).
pub fn rss_crop(h: usize, w: usize) -> Result<(Range<usize>, Range<usize>)> {
    let half = (4 * RSS_KERNEL).min(h.min(w) / 2) / 2;
    if half == 0 {
        return Err(Error::Value(format!(
            "rss maps need a grid of at least 4 x 4 (the owner's crop is empty), got {h} x {w}"
        )));
    }
    Ok((
        (h / 2 - half)..(h / 2 + half),
        (w / 2 - half)..(w / 2 + half),
    ))
}

/// `interpolate(maps.real) + i interpolate(maps.imag)` of `(planes, h, w)` complex maps onto
/// `(planes, ho, wo)`, bilinear, `align_corners=False`.
pub fn bilinear_complex<T: Lerp>(
    maps: &[Complex<T>],
    [planes, h, w]: [usize; 3],
    [ho, wo]: [usize; 2],
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    if out.len() != planes * ho * wo || maps.len() != planes * h * w {
        return Err(Error::Value(format!(
            "bilinear_complex: maps {} for [{planes}, {h}, {w}], out {} for [{planes}, {ho}, {wo}]",
            maps.len(),
            out.len()
        )));
    }
    let n = planes * ho * wo;
    let (re, im): (Vec<T>, Vec<T>) = maps.iter().map(|z| (z.re, z.im)).unzip();
    let (mut ro, mut io) = (vec![T::ZERO; n], vec![T::ZERO; n]);
    bilinear(&re, [planes, h, w], [ho, wo], &mut ro, false, threads)?;
    bilinear(&im, [planes, h, w], [ho, wo], &mut io, false, threads)?;
    for ((o, &r), &i) in out.iter_mut().zip(&ro).zip(&io) {
        *o = Complex::new(r, i);
    }
    Ok(())
}

/// The rss maps of `kspace` `(B, C, H, W)` into `out` (same shape).
pub fn rss_maps_threads<T: FftReal + Lerp>(
    kspace: &[Complex<T>],
    [b, c, h, w]: [usize; 4],
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()>
where
    Complex<T>: Elem<R = T>,
{
    let n = b * c * h * w;
    if kspace.len() != n || out.len() != n || c == 0 {
        return Err(Error::Value(format!(
            "rss maps: kspace {} and out {} for [{b}, {c}, {h}, {w}]",
            kspace.len(),
            out.len()
        )));
    }
    let (rows, cols) = rss_crop(h, w)?;
    let (ch, cw) = (rows.len(), cols.len());
    let mut img = vec![Complex::new(T::ZERO, T::ZERO); n];
    fft2c_into(kspace, &mut img, (h, w, 1), Dir::Inverse, threads)?;
    let mut crop = Vec::with_capacity(b * c * ch * cw);
    for plane in img.chunks_exact(h * w) {
        for r in rows.clone() {
            crop.extend_from_slice(&plane[r * w + cols.start..r * w + cols.end]);
        }
    }
    drop(img);
    let mut root = vec![T::ZERO; b * ch * cw];
    rss_threads(&crop, &[b, c, ch * cw], 1, &mut root, threads)?;
    let eps = <T as Real>::from_f64(RSS_EPS);
    for (k, z) in crop.iter_mut().enumerate() {
        let (bi, p) = (k / (c * ch * cw), k % (ch * cw));
        *z = z.over(root[bi * ch * cw + p] + eps);
    }
    bilinear_complex(&crop, [b * c, ch, cw], [h, w], out, threads)
}
