//! The numerics of `operator_consistent` (`operator_consistent_augmentation.py`): the layouts
//! between a TorchIO interleaved k-space `(2C, W, H, D)` and the canonical complex `(D, C, PE, RO)`
//! (`sample::layout`), the grid element `T_g` as an exact index map on the last two axes
//! (`apply_grid_element`: byte gathers of `kernels::math::pad::{flip_maps, roll_maps}` and a
//! transpose), and one key's re-simulation `y' = M F (T_g S)(T_g x) + scale M L w`
//! (`kernels::fft::fft2c`, the owner's Cholesky factor `L` through `kernels::linalg::mix`).
//! Peak memory: per key, its canonical copy, `y`, and the noise in float64 and in the compute
//! precision.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::names::{List, Names};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::linalg::mix::mix_threads;
use super::super::super::kernels::linalg::{C64, Planes, PlanesMut};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::pad::{flip_maps, roll_maps};
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{
    PeAxis, TensorLayout, convert_threads, join_pairs, split_pairs,
};
use super::super::stage::crop_pad::gathered;
use super::intensity_aug::torch_int_name;
use super::layout::permuted;
use num_complex::Complex;

/// `GridGroup`: the grid-exact elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    FlipPe,
    FlipRo,
    Rot90,
    Shift,
}

impl Group {
    pub fn parse(s: &str) -> Result<Group> {
        const NAMES: Names<Group> = Names::pairs(
            &[
                ("flip_pe", Group::FlipPe),
                ("flip_ro", Group::FlipRo),
                ("rot90", Group::Rot90),
                ("shift", Group::Shift),
            ],
            "'{name}' is not a valid GridGroup",
            List::Plain,
        );
        Ok(NAMES.parse(s)?)
    }

    pub fn value(self) -> &'static str {
        match self {
            Group::FlipPe => "flip_pe",
            Group::FlipRo => "flip_ro",
            Group::Rot90 => "rot90",
            Group::Shift => "shift",
        }
    }
}

/// `GridElement`: the group and its `(PE, RO)` roll (`SHIFT` only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    pub group: Group,
    pub shift: (i64, i64),
}

/// `apply_grid_element(t, element, -2)` on a canonical `(D, C, PE, RO)` array of any dtype.
pub fn apply_element(x: &Array<'_>, el: Element, t: usize) -> Result<Array<'static>> {
    let sh = x.shape();
    let fill = vec![0u8; x.itemsize()];
    match el.group {
        Group::FlipPe => gathered(x, flip_maps(sh, &[2])?, &fill, t),
        Group::FlipRo => gathered(x, flip_maps(sh, &[3])?, &fill, t),
        Group::Shift => gathered(x, roll_maps(sh, &[0, 0, el.shift.0, el.shift.1])?, &fill, t),
        Group::Rot90 => {
            if sh[2] != sh[3] {
                return Err(Error::Value(format!(
                    "rot90 needs a square grid, got ({}, {}).",
                    sh[2], sh[3]
                )));
            }
            // torch.rot90(t, 1, (-2, -1)) is flip(-1) then the transpose.
            permuted(
                &gathered(x, flip_maps(sh, &[3])?, &fill, t)?,
                &[0, 1, 3, 2],
                t,
            )
        }
    }
}

/// The compute precision of a complex array, widened to `T`.
pub fn complex_as<T: Real>(x: &Array<'_>) -> Result<Vec<Complex<T>>> {
    let f = |re: f64, im: f64| Complex::new(T::from_f64(re), T::from_f64(im));
    match x.dtype() {
        DType::C64 => Ok((x.view::<Complex<f32>>()?.iter())
            .map(|z| f(f64::from(z.re), f64::from(z.im)))
            .collect()),
        DType::C128 => Ok(x.view::<C64>()?.iter().map(|z| f(z.re, z.im)).collect()),
        d => Err(Error::Type(format!(
            "expected complex data, got torch.{}",
            d.name()
        ))),
    }
}

/// `_kspace_batch`: an interleaved `(2C, W, H, D)` k-space as canonical complex `(D, C, PE, RO)`
/// in `T`, and the canonical shape. The owner's errors for an odd count and a non-float dtype.
pub fn key_canonical<T: Real>(
    x: &Array<'_>,
    pe: PeAxis,
    t: usize,
) -> Result<(Vec<Complex<T>>, [usize; 4])> {
    let sh = x.shape();
    if !sh[0].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "k-space needs interleaved Re/Im channels, got {}.",
            sh[0]
        )));
    }
    let plane = sh[1] * sh[2] * sh[3];
    let mut z = vec![Complex::new(T::ZERO, T::ZERO); x.len() / 2];
    let lift = |v: f64| T::from_f64(v);
    match x.dtype() {
        DType::F32 => join_pairs(x.view::<f32>()?, plane, &mut z, |v| lift(f64::from(v))),
        DType::F64 => join_pairs(x.view::<f64>()?, plane, &mut z, lift),
        DType::F16 => join_pairs(x.view::<F16>()?, plane, &mut z, |v| lift(v.to_f64())),
        d => {
            let name = match d {
                DType::BF16 => "BFloat16",
                DType::C64 => "ComplexFloat",
                DType::C128 => "ComplexDouble",
                d => torch_int_name(d).unwrap_or(d.name()),
            };
            return Err(Error::Runtime(format!(
                "view_as_complex is only supported for half, float and double tensors, but got \
                 a tensor of scalar type: {name}"
            )));
        }
    }
    let tio = [sh[0] / 2, sh[1], sh[2], sh[3]];
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); z.len()];
    let can = convert_threads(
        &z,
        &tio,
        TensorLayout::Tio,
        TensorLayout::Canonical,
        pe,
        &mut out,
        t,
    )?;
    Ok((out, [can[0], can[1], can[2], can[3]]))
}

/// `_batch_to_kspace`: canonical complex `(D, C, PE, RO)` back to interleaved `(2C, W, H, D)` in
/// `dtype` (the key's own).
pub fn key_tio<T: Real>(
    y: &[Complex<T>],
    can: [usize; 4],
    pe: PeAxis,
    dtype: DType,
    t: usize,
) -> Result<Array<'static>> {
    let mut z = vec![Complex::new(T::ZERO, T::ZERO); y.len()];
    let sh = convert_threads(
        y,
        &can,
        TensorLayout::Canonical,
        TensorLayout::Tio,
        pe,
        &mut z,
        t,
    )?;
    let (plane, out_sh) = (sh[1] * sh[2] * sh[3], [2 * sh[0], sh[1], sh[2], sh[3]]);
    match dtype {
        DType::F32 => {
            let mut o = vec![0f32; 2 * z.len()];
            split_pairs(&z, plane, &mut o, |v| v.to_f64() as f32);
            Array::owned(&out_sh, o)
        }
        DType::F64 => {
            let mut o = vec![0f64; 2 * z.len()];
            split_pairs(&z, plane, &mut o, |v| v.to_f64());
            Array::owned(&out_sh, o)
        }
        DType::F16 => {
            let mut o = vec![F16::from_f32(0.0); 2 * z.len()];
            split_pairs(&z, plane, &mut o, |v| F16::from_f64(v.to_f64()));
            Array::owned(&out_sh, o)
        }
        d => Err(Error::Type(format!(
            "k-space dtype torch.{} is not served",
            d.name()
        ))),
    }
}

/// One key's `y' = M fft2c(x' S') + scale (L w) * (M > 0)`, canonical `(D, C, PE, RO)`. `x`
/// `(D, PE, RO)`, `w` the standard complex normals `(D, C, PE, RO)` in float64, `chol` `C x C`.
#[allow(clippy::too_many_arguments)]
pub fn resimulate<T: Real + FftReal>(
    x: &[Complex<T>],
    maps: &[Complex<T>],
    mask: &[T],
    w: &[C64],
    chol: &[C64],
    scale: f64,
    [d, c, p, r]: [usize; 4],
    t: usize,
) -> Result<Vec<Complex<T>>> {
    let plane = p * r;
    let mut y: Vec<Complex<T>> = maps
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let v = x[(i / (c * plane)) * plane + i % plane];
            Complex::new(v.re * s.re - v.im * s.im, v.re * s.im + v.im * s.re)
        })
        .collect();
    fft2c(&mut y, (p, r, 1), Dir::Forward, t)?;
    let mut z = vec![C64::new(0.0, 0.0); w.len()];
    let shape = (d, c, plane);
    mix_threads(
        chol,
        false,
        Planes::Complex(w),
        shape,
        c,
        PlanesMut::Complex(&mut z),
        t,
    )?;
    let s = <T as Real>::from_f64(scale);
    for (i, (o, zz)) in y.iter_mut().zip(&z).enumerate() {
        let m = mask[(i / (c * plane)) * plane + i % plane];
        let keep = if m > T::ZERO {
            <T as Real>::from_f64(1.0)
        } else {
            T::ZERO
        };
        let (zr, zi) = (<T as Real>::from_f64(zz.re), <T as Real>::from_f64(zz.im));
        o.re = o.re * m + s * (zr * keep);
        o.im = o.im * m + s * (zi * keep);
    }
    Ok(y)
}

/// `(|k|.sum(coils) > 0)` per `(D, PE, RO)` as 0 or 1 (a NaN coil gives 0, as the owner's sum).
pub fn support<T: Real>(k: &[Complex<T>], [d, c, p, r]: [usize; 4]) -> Vec<T> {
    let plane = p * r;
    let mut m = vec![T::ZERO; d * plane];
    for (j, o) in m.iter_mut().enumerate() {
        let (dd, q) = (j / plane, j % plane);
        let mut sum = T::ZERO;
        for ch in 0..c {
            let z = k[(dd * c + ch) * plane + q];
            sum = sum + T::hypot(z.re, z.im);
        }
        *o = if sum > T::ZERO {
            T::from_f64(1.0)
        } else {
            T::ZERO
        };
    }
    m
}
