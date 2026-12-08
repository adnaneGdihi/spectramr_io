//! The two volume layouts in use and the explicit conversions between them, plus the complex
//! encodings of `data/volumes/types.py` and the on-disk -> TorchIO rule of `encodings.py`.
//!
//! - [`TensorLayout::Tio`] `(C, W, H, D)`: what a `Subject` image holds.
//! - [`TensorLayout::Canonical`] `(S, C, PE, RO)`: the degradation simulator's per-subject layout, as
//!   production builds it: `tio_to_canonical(t, pe)[0].transpose(0, 1)` (`sim2rank_degradation.py`,
//!   `operator_consistent_augmentation.py`). Which of `W`/`H` is phase-encode is DECLARED
//!   (`pe_axis`), never inferred (`data/transforms/layout.py`).
//!
//! All conversions are pure index moves: bitwise against the Python owners (goldens).

use super::super::core::error::{Error, Result};
use super::super::core::shape::permuted_shape;
use super::super::kernels::math::Real;
use super::super::kernels::math::permute::permute_threads;
use super::array::{Array, PlaneElem};
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorLayout {
    Tio,
    Canonical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeAxis {
    W,
    H,
}

impl PeAxis {
    /// `data.acquisition.phase_encode_axis`: plane dim -2 is TorchIO's first spatial axis `W`.
    pub fn from_int(v: i64) -> Result<PeAxis> {
        match v {
            -2 => Ok(PeAxis::W),
            -1 => Ok(PeAxis::H),
            _ => Err(Error::Value(format!(
                "phase_encode_axis must be -1 or -2, got {v}"
            ))),
        }
    }

    /// A declared `phase_encode_axis`: `None` or anything but -1 or -2 raises, naming `what`.
    pub fn from_declared(v: Option<i64>, what: &str) -> Result<PeAxis> {
        let v = v.ok_or_else(|| {
            Error::Value(format!(
                "{what} needs phase_encode_axis (-1 or -2), got None"
            ))
        })?;
        PeAxis::from_int(v).map_err(|e| Error::Value(format!("{what} {e}")))
    }

    pub fn parse(s: &str) -> Result<PeAxis> {
        match s {
            "W" => Ok(PeAxis::W),
            "H" => Ok(PeAxis::H),
            _ => Err(Error::Value(format!(
                "pe_axis must be one of ['W', 'H'], got {s:?}"
            ))),
        }
    }
}

/// The permutation taking a `from` array to `to`.
pub fn perm(from: TensorLayout, to: TensorLayout, pe: PeAxis) -> [usize; 4] {
    let fwd = match pe {
        PeAxis::W => [3, 0, 1, 2],
        PeAxis::H => [3, 0, 2, 1],
    };
    match (from, to) {
        (TensorLayout::Tio, TensorLayout::Canonical) => fwd,
        (TensorLayout::Canonical, TensorLayout::Tio) => {
            let mut inv = [0; 4];
            for (i, &p) in fwd.iter().enumerate() {
                inv[p] = i;
            }
            inv
        }
        _ => [0, 1, 2, 3],
    }
}

/// `src` (4-D, in `from`) written in `to`; returns the output shape.
pub fn convert_threads<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    from: TensorLayout,
    to: TensorLayout,
    pe: PeAxis,
    dst: &mut [T],
    threads: usize,
) -> Result<Vec<usize>> {
    if shape.len() != 4 {
        return Err(Error::Value(format!(
            "a {from:?} volume is 4-D, got shape {shape:?}"
        )));
    }
    let p = perm(from, to, pe);
    permute_threads(src, shape, &p, dst, threads)?;
    permuted_shape(shape, &p)
}

fn axis_of(dim: isize, ndim: usize) -> Result<usize> {
    let d = if dim < 0 { dim + ndim as isize } else { dim };
    if d < 0 || d as usize + 3 > ndim {
        return Err(Error::Value(format!(
            "channel axis {dim} needs two axes after it in {ndim} dims"
        )));
    }
    Ok(d as usize)
}

/// The element count of one channel's plane: the product of the axes after `axis`.
pub fn plane_after(shape: &[usize], axis: usize) -> usize {
    shape[axis + 1..].iter().product()
}

/// Every `plane`-long run of complex `src` becomes a real run then an imaginary run of `dst`,
/// each element through `f`. The caller checks `dst.len() == 2 * src.len()`.
pub fn split_pairs<S: Copy, D>(
    src: &[Complex<S>],
    plane: usize,
    dst: &mut [D],
    f: impl Fn(S) -> D,
) {
    if plane == 0 {
        return;
    }
    for (z, out) in src.chunks_exact(plane).zip(dst.chunks_exact_mut(2 * plane)) {
        let (re, im) = out.split_at_mut(plane);
        for ((r, i), v) in re.iter_mut().zip(im.iter_mut()).zip(z) {
            *r = f(v.re);
            *i = f(v.im);
        }
    }
}

/// The inverse of [`split_pairs`]: each real run and the imaginary run after it form one complex
/// run of `dst`. The caller checks `src.len() == 2 * dst.len()`.
pub fn join_pairs<S: Copy, D>(src: &[S], plane: usize, dst: &mut [Complex<D>], f: impl Fn(S) -> D) {
    if plane == 0 {
        return;
    }
    for (pair, out) in src.chunks_exact(2 * plane).zip(dst.chunks_exact_mut(plane)) {
        let (re, im) = pair.split_at(plane);
        for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
            *o = Complex::new(f(r), f(i));
        }
    }
}

/// `complex_to_channel_stacked(x, dim)`: `(.., C, ..)` complex -> `(.., 2C, ..)` real with
/// `[Re c0, Im c0, Re c1, ..]`. Returns the output shape.
pub fn complex_to_channel_stacked<T: Real>(
    src: &[Complex<T>],
    shape: &[usize],
    dim: isize,
    dst: &mut [T],
) -> Result<Vec<usize>> {
    if shape.len() < 3 {
        return Err(Error::Value(format!(
            "channel-stacked layout needs (..., C, H, W), got {shape:?}"
        )));
    }
    let c = axis_of(dim, shape.len())?;
    let n = super::super::core::shape::numel(shape, 16)?;
    if src.len() != n || dst.len() != 2 * n {
        return Err(Error::Value(format!(
            "shape {shape:?}: input {}, output {}",
            src.len(),
            dst.len()
        )));
    }
    split_pairs(src, plane_after(shape, c), dst, |v| v);
    let mut out = shape.to_vec();
    out[c] *= 2;
    Ok(out)
}

/// [`complex_to_channel_stacked`] on axis 0 as an owned array `(2C, ...)`.
pub fn channel_stacked_array<T: Real + PlaneElem>(
    z: &[Complex<T>],
    shape: &[usize],
) -> Result<Array<'static>> {
    let mut out = vec![T::ZERO; 2 * z.len()];
    let s = complex_to_channel_stacked(z, shape, 0, &mut out)?;
    Array::owned(&s, out)
}

/// `channel_stacked_to_complex(x)`: `(.., 2C, H, W)` real -> `(.., C, H, W)` complex (axis -3).
pub fn channel_stacked_to_complex<T: Real>(
    src: &[T],
    shape: &[usize],
    dst: &mut [Complex<T>],
) -> Result<Vec<usize>> {
    let nd = shape.len();
    if nd < 3 || !shape[nd - 3].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "channel-stacked layout needs an even channel dim, got {shape:?}"
        )));
    }
    let n = super::super::core::shape::numel(shape, 8)?;
    if src.len() != n || 2 * dst.len() != n {
        return Err(Error::Value(format!(
            "shape {shape:?}: input {}, output {}",
            src.len(),
            dst.len()
        )));
    }
    join_pairs(src, plane_after(shape, nd - 3), dst, |v| v);
    let mut out = shape.to_vec();
    out[nd - 3] /= 2;
    Ok(out)
}

/// `encodings._to_channels_first`: the `(C, X, Y, Z)` shape of an on-disk array and the
/// permutation that reads it (applied to the disk array viewed as `view`).
pub struct ChannelsFirst {
    pub view: [usize; 4],
    pub perm: [usize; 4],
}

pub fn channels_first(disk: &[usize]) -> Result<ChannelsFirst> {
    Ok(match *disk {
        [x, y] => ChannelsFirst {
            view: [1, x, y, 1],
            perm: [0, 1, 2, 3],
        },
        [x, y, z] => ChannelsFirst {
            view: [1, x, y, z],
            perm: [0, 1, 2, 3],
        },
        [x, y, z, c] => ChannelsFirst {
            view: [x, y, z, c],
            perm: [3, 0, 1, 2],
        },
        [x, y, z, 1, c] => ChannelsFirst {
            view: [x, y, z, c],
            perm: [3, 0, 1, 2],
        },
        _ => {
            return Err(Error::Value(format!(
                "cannot read a {}-D array with shape {disk:?} as (C,X,Y,Z)",
                disk.len()
            )));
        }
    })
}

/// A permutation of elements of `itemsize` bytes: one copy kernel per element size, whatever
/// the dtype. Callers that serve only some dtypes refuse the others before calling.
pub fn permute_bytes(
    src: &[u8],
    itemsize: usize,
    shape: &[usize],
    perm: &[usize],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    fn typed<const N: usize>(
        s: &[u8],
        shape: &[usize],
        p: &[usize],
        d: &mut [u8],
        t: usize,
    ) -> Result<()> {
        let (s, _) = s.as_chunks::<N>();
        let (d, _) = d.as_chunks_mut::<N>();
        permute_threads(s, shape, p, d, t)
    }
    match itemsize {
        1 => typed::<1>(src, shape, perm, dst, threads),
        2 => typed::<2>(src, shape, perm, dst, threads),
        4 => typed::<4>(src, shape, perm, dst, threads),
        8 => typed::<8>(src, shape, perm, dst, threads),
        16 => typed::<16>(src, shape, perm, dst, threads),
        n => Err(Error::Unsupported(format!("elements of {n} bytes"))),
    }
}
