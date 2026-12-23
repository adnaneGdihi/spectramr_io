//! `data.processing.image_domain_crop_or_pad`: k-space brought to a fixed field of view through its
//! image (`ifft2c`, centred crop or pad, `fft2c`), after `crop_or_pad_kspace_in_image_domain`
//! (spectraMR `data/stage_common/image_domain_crop.py`). Runs on the item's `(C, H, W, D)` array,
//! before the coil head stage, as the owner runs it before its coil processing.
//!
//! A never-acquired line is an exact zero and readers find the acquired lines by that rule, so each
//! in-plane axis's support is read before the transform, mapped to the new grid and re-zeroed.
//!
//! Equivalence: allclose (the FFT); the support and placement rules are exact. CPU only: dataset
//! items have no device kernel. Peak memory: the input, its image and the output.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Dir, FftReal, fft2c_into};
use super::super::sample::{Array, PlaneElem};
use super::options::Options;
use num_complex::Complex;
use std::ops::Range;

/// The declared option, `None` when the arm does not give it.
pub fn option(o: &Options<'_>) -> Result<Option<[usize; 2]>> {
    if !o.given("image_domain_crop_or_pad") {
        return Ok(None);
    }
    target(&o.ints("image_domain_crop_or_pad")?).map(Some)
}

/// [`crop_or_pad_kspace`] on an item's primary array; an image item raises the owner's text.
pub fn crop_or_pad_item(
    a: Array<'static>,
    is_kspace: bool,
    size: [usize; 2],
) -> Result<Array<'static>> {
    if !is_kspace {
        return Err(Error::Value(
            "data.processing.image_domain_crop_or_pad resizes raw k-space, but this record \
             served an image. Drop the knob or serve k-space."
                .into(),
        ));
    }
    crop_or_pad_kspace(a, size)
}

/// A `[height, width]` pair of positive ints, else the owner's ValueError.
pub fn target(size: &[i64]) -> Result<[usize; 2]> {
    match *size {
        [h, w] if h > 0 && w > 0 => Ok([h as usize, w as usize]),
        _ => Err(Error::Value(format!(
            "image_domain_crop_or_pad must hold two positive integers; got {size:?}."
        ))),
    }
}

/// The overlap of a centred fit of one axis, as `(source, destination)` ranges: index `n / 2` (the
/// DC position `fft2c` assumes) stays at `m / 2`.
fn centred(n: usize, m: usize) -> (Range<usize>, Range<usize>) {
    if n >= m {
        let start = n / 2 - m / 2;
        (start..start + m, 0..m)
    } else {
        let start = m / 2 - n / 2;
        (0..n, start..start + n)
    }
}

/// `support` of an `n`-line axis on the `m`-line grid of the resized image: output line `j` is
/// acquired when the input line nearest `(j - m/2) * n/m + n/2` is (ties to even, `torch.round`).
fn remap(support: &[bool], m: usize) -> Vec<bool> {
    let n = support.len();
    if n == m {
        return support.to_vec();
    }
    (0..m)
        .map(|j| {
            let at = ((j as f64 - (m / 2) as f64) * n as f64 / m as f64 + (n / 2) as f64)
                .round_ties_even();
            at >= 0.0 && at < n as f64 && support[at as usize]
        })
        .collect()
}

fn resize<T: FftReal + PlaneElem>(a: &Array<'_>, [th, tw]: [usize; 2]) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let [c, h, w, d] = <[usize; 4]>::try_from(a.shape()).map_err(|_| {
        Error::Value(format!(
            "expected (C, H, W, D) k-space; got {:?}",
            a.shape()
        ))
    })?;
    let src = a.view::<Complex<T>>()?;
    let zero = Complex::new(T::zero(), T::zero());

    // `abs().sum() > 0` per line: a non-zero line, and (as the sum) no NaN in it.
    let (mut rows, mut cols) = (vec![(false, false); h], vec![(false, false); w]);
    for (i, v) in src.iter().enumerate() {
        let (row, col) = (i / (w * d) % h, i / d % w);
        let seen = (*v != zero, v.re.is_nan() || v.im.is_nan());
        for s in [&mut rows[row], &mut cols[col]] {
            *s = (s.0 || seen.0, s.1 || seen.1);
        }
    }
    let support =
        |s: Vec<(bool, bool)>| s.iter().map(|&(any, nan)| any && !nan).collect::<Vec<_>>();
    let rows = remap(&support(rows), th);
    let cols = remap(&support(cols), tw);

    let mut image = vec![zero; src.len()];
    fft2c_into(src, &mut image, (h, w, d), Dir::Inverse, 1)?;
    let ((hs, hd), (ws, wd)) = (centred(h, th), centred(w, tw));
    let mut fitted = vec![zero; c * th * tw * d];
    for coil in 0..c {
        for (from, to) in hs.clone().zip(hd.clone()) {
            let s = ((coil * h + from) * w + ws.start) * d;
            let t = ((coil * th + to) * tw + wd.start) * d;
            let n = ws.len() * d;
            fitted[t..t + n].copy_from_slice(&image[s..s + n]);
        }
    }
    drop(image);
    let mut out = vec![zero; fitted.len()];
    fft2c_into(&fitted, &mut out, (th, tw, d), Dir::Forward, 1)?;
    for (i, line) in out.chunks_exact_mut(d).enumerate() {
        if !(rows[i / tw % th] && cols[i % tw]) {
            line.fill(zero);
        }
    }
    Array::owned(&[c, th, tw, d], out)
}

/// `a` (`(C, H, W, D)` complex k-space) on the `size` plane; unchanged when it is already there.
pub fn crop_or_pad_kspace(a: Array<'static>, size: [usize; 2]) -> Result<Array<'static>> {
    if matches!(*a.shape(), [_, h, w, _] if [h, w] == size) && a.dtype().is_complex() {
        return Ok(a);
    }
    match a.dtype() {
        DType::C64 => resize::<f32>(&a, size),
        DType::C128 => resize::<f64>(&a, size),
        dt => Err(Error::Type(format!(
            "image_domain_crop_or_pad needs complex k-space; got {}.",
            dt.name()
        ))),
    }
}

#[cfg(test)]
#[path = "tests_fov_crop.rs"]
mod tests;
