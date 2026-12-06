//! `SmartGeometricStandardization` (`data/transforms/geometric.py:53`): each of `input`,
//! `target`, `mri`, `sensitivity`, `sensitivity_complex` whose `(H, W)` (axes 1, 2 of
//! `(C, H, W, D)`) is not the target is resized when square (bilinear, a `LabelMap` nearest:
//! [`kernels::interp::bilinear`] on every `(c, d)` plane, a complex image's real and imaginary
//! parts as separate planes, as the owner's `view_as_real`) or else centre padded with zeros
//! and centre cropped (`stage::crop_pad`). The affine is kept, as the owner's `set_data`
//! (`geometric.py:191-192`): after a resize it no longer states the spacing (owner defect,
//! reproduced).
//!
//! Equivalence: bitwise against the owner on torch's AVX2/AVX-512 kernels (the bilinear
//! kernel's level); crop and pad bitwise in every dtype. Bilinear serves float32, float64,
//! complex64, complex128 and nearest also uint8; any other dtype raises by name (torch raises
//! or runs a fixed-point kernel there). No draws. Peak memory: the image's planes gathered
//! `(c, d, part, H, W)` plus the resized planes and the output image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::bilinear::{Lerp, bilinear, check_sizes, nearest_taps};
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::Kind;
use super::super::super::sample::subject::Subject;
use super::super::spatial::{gather_bytes, out_shape};
use super::super::stage::crop_pad::{cropped, padded};
use super::super::stage::{Stage, StageCtx, put};
use num_complex::Complex;

/// The owner's `include_keys`.
pub const KEYS: [&str; 5] = [
    "input",
    "target",
    "mri",
    "sensitivity",
    "sensitivity_complex",
];

pub struct SmartGeometric {
    /// `(H, W)`: the owner's `target_shape[:2]`.
    pub target: [usize; 2],
}

/// Element `i`'s scalar `part` of `(C, H, W, D)` -> planes `(c, d, part, H, W)`.
fn planes<T: Copy + Default>(
    get: impl Fn(usize, usize) -> T,
    [c, h, w, d]: [usize; 4],
    parts: usize,
) -> Vec<T> {
    let plane = h * w;
    let mut out = vec![T::default(); c * d * parts * plane];
    for ci in 0..c {
        for di in 0..d {
            for part in 0..parts {
                let dst = &mut out[((ci * d + di) * parts + part) * plane..][..plane];
                for (k, o) in dst.iter_mut().enumerate() {
                    *o = get((ci * plane + k) * d + di, part);
                }
            }
        }
    }
    out
}

/// The inverse of [`planes`] at the output size.
fn unplanes<T: Copy + Default>(p: &[T], [c, h, w, d]: [usize; 4], parts: usize) -> Vec<T> {
    let mut out = vec![T::default(); p.len()];
    let plane = h * w;
    for ci in 0..c {
        for di in 0..d {
            for part in 0..parts {
                let src = &p[((ci * d + di) * parts + part) * plane..][..plane];
                for (k, &s) in src.iter().enumerate() {
                    out[((ci * h * w + k) * d + di) * parts + part] = s;
                }
            }
        }
    }
    out
}

fn resized<T: Lerp + Default + PlaneElem>(
    get: impl Fn(usize, usize) -> T,
    sh: [usize; 4],
    parts: usize,
    target: [usize; 2],
    t: usize,
) -> Result<Vec<T>> {
    let [c, h, w, d] = sh;
    let src = planes(get, sh, parts);
    let mut dst = vec![T::default(); c * d * parts * target[0] * target[1]];
    bilinear(&src, [c * d * parts, h, w], target, &mut dst, false, t)?;
    Ok(unplanes(&dst, [c, target[0], target[1], d], parts))
}

fn real_image<T: Lerp + Default + PlaneElem>(
    x: &Array<'_>,
    target: [usize; 2],
    t: usize,
) -> Result<Array<'static>> {
    let (s, v) = (x.shape(), x.view::<T>()?);
    let o = resized(|i, _| v[i], [s[0], s[1], s[2], s[3]], 1, target, t)?;
    Array::owned(&[s[0], target[0], target[1], s[3]], o)
}

/// A complex image's real and imaginary parts as planes, as the owner's `view_as_real`.
fn complex_image<T: Lerp + Default + PlaneElem>(
    x: &Array<'_>,
    target: [usize; 2],
    t: usize,
) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let (s, z) = (x.shape(), x.view::<Complex<T>>()?);
    let part = |i: usize, p: usize| if p == 0 { z[i].re } else { z[i].im };
    let o = resized(part, [s[0], s[1], s[2], s[3]], 2, target, t)?;
    let pairs = o
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex::new(re, im))
        .collect();
    Array::owned(&[s[0], target[0], target[1], s[3]], pairs)
}

fn bilinear_image(x: &Array<'_>, target: [usize; 2], t: usize) -> Result<Array<'static>> {
    match x.dtype() {
        DType::F32 => real_image::<f32>(x, target, t),
        DType::F64 => real_image::<f64>(x, target, t),
        DType::C64 => complex_image::<f32>(x, target, t),
        DType::C128 => complex_image::<f64>(x, target, t),
        d => Err(unserved(d, "bilinear")),
    }
}

fn unserved(d: DType, mode: &str) -> Error {
    Error::Type(format!(
        "SmartGeometricStandardization on the plane resizes ({mode}) float32, float64, complex64 \
         or complex128{} images, not torch.{}",
        if mode == "nearest" { " or uint8" } else { "" },
        d.name()
    ))
}

fn nearest_image(x: &Array<'_>, target: [usize; 2], t: usize) -> Result<Array<'static>> {
    let double = match x.dtype() {
        DType::U8 | DType::F32 | DType::C64 => false,
        DType::F64 | DType::C128 => true,
        d => return Err(unserved(d, "nearest")),
    };
    let s = x.shape();
    let small = target[0] + target[1] <= 128;
    let idx = |n: usize| (0..n as isize).collect::<Vec<_>>();
    let tap = |n_in, n_out| -> Vec<isize> {
        nearest_taps(n_in, n_out, small, double)
            .into_iter()
            .map(|i| i as isize)
            .collect()
    };
    let maps = vec![
        idx(s[0]),
        tap(s[1], target[0]),
        tap(s[2], target[1]),
        idx(s[3]),
    ];
    let mut out = Array::zeros_of(x.dtype(), &out_shape(&maps))?;
    gather_bytes(
        x.bytes(),
        x.itemsize(),
        s,
        &maps,
        &vec![0; x.itemsize()],
        out.bytes_mut()?,
        t,
    )?;
    Ok(out)
}

/// The owner's centre pad (zeros) then centre crop of axes 1 and 2.
fn crop_or_pad(x: &Array<'_>, [th, tw]: [usize; 2], t: usize) -> Result<Array<'static>> {
    let s = x.shape();
    let pad = |n: usize, m: usize| m.saturating_sub(n);
    let (ph, pw) = (pad(s[1], th), pad(s[2], tw));
    let x = if ph > 0 || pw > 0 {
        padded(
            x,
            [ph / 2, ph - ph / 2, pw / 2, pw - pw / 2, 0, 0],
            PadMode::Constant,
            0.0,
            t,
        )?
    } else {
        cropped(x, [0; 6], t)?
    };
    let (h, w) = (x.shape()[1], x.shape()[2]);
    if h <= th && w <= tw {
        return Ok(x);
    }
    let (sh, sw) = ((h - th) / 2, (w - tw) / 2);
    cropped(&x, [sh, h - th - sh, sw, w - tw - sw, 0, 0], t)
}

impl Stage for SmartGeometric {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let [th, tw] = self.target;
        let names: Vec<(String, Kind)> = s
            .images(false)
            .into_iter()
            .filter(|(n, _)| KEYS.contains(n))
            .map(|(n, i)| (n.to_owned(), i.kind))
            .collect();
        for (name, kind) in names {
            let x = s.image(&name)?.data();
            if x.ndim() != 4 {
                return Err(Error::Value(format!(
                    "SmartGeometricStandardization reads (C, H, W, D) images; {name:?} has shape {:?}",
                    x.shape()
                )));
            }
            let (h, w) = (x.shape()[1], x.shape()[2]);
            if h == th && w == tw {
                continue;
            }
            let out = if h == w {
                check_sizes([h, w], [th, tw])?;
                match kind {
                    Kind::Label => nearest_image(x, self.target, ctx.threads)?,
                    _ => bilinear_image(x, self.target, ctx.threads)?,
                }
            } else {
                crop_or_pad(x, self.target, ctx.threads)?
            };
            put(s, &name, out)?;
        }
        Ok(())
    }
}
