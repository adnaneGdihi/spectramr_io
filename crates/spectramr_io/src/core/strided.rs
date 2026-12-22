//! A borrowed strided array (numpy's shape, byte strides and item size over one buffer) and the
//! streaming gather the writers use: elements in C order of the view, a bounded chunk at a time.
//! Fortran order is C order of the axis-reversed view; a layout change is an axis permutation,
//! never a copy. Construction checks that every reachable element lies inside the buffer.
//!
//! Peak memory: one chunk (`publish::BUF`). No threads.
//! Not `kernels::math::permute`: that fills a whole output buffer in parallel tiles, this streams
//! a borrowed view in bounded chunks; both walk indices through `core::shape`.

use super::error::{Error, Result};
use super::shape::{advance, c_strides, permuted_shape, unravel};
use std::io::Write;

#[derive(Clone, Debug)]
pub struct View<'a> {
    bytes: &'a [u8],
    origin: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
    item: usize,
}

impl<'a> View<'a> {
    /// Elements at `origin + sum(i_k * strides[k])` bytes of `bytes`, `item` bytes each.
    pub fn new(
        bytes: &'a [u8],
        origin: usize,
        shape: Vec<usize>,
        strides: Vec<isize>,
        item: usize,
    ) -> Result<Self> {
        if shape.len() != strides.len() || item == 0 {
            return Err(Error::Value(format!(
                "view: shape {shape:?}, strides {strides:?}, item {item}"
            )));
        }
        let v = View {
            bytes,
            origin,
            shape,
            strides,
            item,
        };
        if let Some((lo, hi)) = extent(&v.shape, &v.strides, item)? {
            let (lo, hi) = (origin as i128 + lo, origin as i128 + hi);
            if lo < 0 || hi > bytes.len() as i128 {
                return Err(Error::Value(format!(
                    "view {:?} strides {:?} reaches outside its {}-byte buffer",
                    v.shape,
                    v.strides,
                    bytes.len()
                )));
            }
        }
        Ok(v)
    }

    /// A C-contiguous view of `bytes`.
    pub fn contiguous(bytes: &'a [u8], shape: Vec<usize>, item: usize) -> Result<Self> {
        let strides = byte_strides(&shape, item);
        View::new(bytes, 0, shape, strides, item)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn item(&self) -> usize {
        self.item
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// numpy's C-contiguity flag: axes of length 1 are ignored, an empty array is contiguous.
    pub fn is_c_contiguous(&self) -> bool {
        contiguous(self.shape.iter().zip(&self.strides).rev(), self.item)
    }

    /// numpy's F-contiguity flag.
    pub fn is_f_contiguous(&self) -> bool {
        contiguous(self.shape.iter().zip(&self.strides), self.item)
    }

    /// `np.transpose(view, axes)`: axis `k` of the result is axis `axes[k]` of this view.
    pub fn permuted(&self, axes: &[usize]) -> Result<Self> {
        Ok(View {
            shape: permuted_shape(&self.shape, axes)?,
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
            ..self.clone()
        })
    }

    /// The view with its axes in reverse order: its C order is this view's Fortran order.
    pub fn reversed(&self) -> Self {
        let axes: Vec<usize> = (0..self.shape.len()).rev().collect();
        self.permuted(&axes).unwrap_or_else(|_| self.clone())
    }

    /// `view[start_0 : start_0 + shape_0, ...]`, each extent clipped to the view's edge.
    pub fn block(&self, start: &[usize], shape: &[usize]) -> Result<Self> {
        if start.len() != self.shape.len() || shape.len() != self.shape.len() {
            return Err(Error::Value(format!(
                "block {start:?}+{shape:?} of a {}-d view",
                self.shape.len()
            )));
        }
        let mut origin = self.origin as isize;
        let mut clipped = Vec::with_capacity(shape.len());
        for k in 0..shape.len() {
            let s = start[k].min(self.shape[k]);
            origin += s as isize * self.strides[k];
            clipped.push(shape[k].min(self.shape[k] - s));
        }
        let origin = if clipped.contains(&0) {
            self.origin
        } else {
            origin as usize
        };
        View::new(self.bytes, origin, clipped, self.strides.clone(), self.item)
    }

    /// Fill `out`, a zeroed C-order buffer of shape `padded` (each extent >= this view's), with
    /// this view at its origin; the rest stays zero.
    pub fn gather_padded(&self, out: &mut [u8], padded: &[usize]) {
        if padded == self.shape.as_slice() {
            return self.gather(0, out);
        }
        let nd = self.shape.len();
        if self.is_empty() {
            return;
        }
        let (row, item) = (self.shape[nd - 1], self.item);
        let pstrides = c_strides(padded);
        let mut idx = vec![0; nd - 1];
        for r in 0..self.len() / row {
            let at: usize = idx.iter().zip(&pstrides).map(|(i, s)| i * s).sum::<usize>() * item;
            self.gather(r * row, &mut out[at..at + row * item]);
            advance(&mut idx, &self.shape[..nd - 1]);
        }
    }

    /// The bytes in C order when the view is C-contiguous with positive strides.
    pub fn as_c_bytes(&self) -> Option<&'a [u8]> {
        let positive = self.strides.iter().all(|&s| s >= 0);
        (self.is_c_contiguous() && positive).then(|| {
            let n = self.len() * self.item;
            &self.bytes[self.origin.min(self.bytes.len())..][..n]
        })
    }

    /// Fill `out` with whole elements in C order, starting at element `start`.
    pub fn gather(&self, start: usize, out: &mut [u8]) {
        let (n, item) = (out.len() / self.item, self.item);
        let nd = self.shape.len();
        if n == 0 {
            return;
        }
        if nd == 0 {
            out[..item].copy_from_slice(&self.bytes[self.origin..self.origin + item]);
            return;
        }
        let mut idx = unravel(start, &self.shape);
        let (last, step) = (self.shape[nd - 1], self.strides[nd - 1]);
        let mut done = 0;
        while done < n {
            let mut at = self.origin as isize;
            for k in 0..nd {
                at += idx[k] as isize * self.strides[k];
            }
            let run = (last - idx[nd - 1]).min(n - done);
            let dst = &mut out[done * item..(done + run) * item];
            copy_run(self.bytes, at, step, item, dst);
            done += run;
            idx[nd - 1] += run;
            if idx[nd - 1] == last {
                idx[nd - 1] = 0;
                advance(&mut idx[..nd - 1], &self.shape[..nd - 1]);
            }
        }
    }

    /// Write every element in C order to `out`, `chunk` bytes at most at a time (zero copy when
    /// contiguous); `fix` runs on each gathered chunk (a byte swap) before it is written.
    pub fn stream(
        &self,
        out: &mut impl Write,
        chunk: usize,
        fix: impl Fn(&mut [u8]),
    ) -> std::io::Result<()> {
        let per = (chunk / self.item).max(1);
        let mut buf = vec![0u8; per.min(self.len()) * self.item];
        let mut start = 0;
        while start < self.len() {
            let n = per.min(self.len() - start);
            let part = &mut buf[..n * self.item];
            self.gather(start, part);
            fix(part);
            out.write_all(part)?;
            start += n;
        }
        Ok(())
    }
}

/// The byte range `[lo, hi)` the elements of `(shape, strides, item)` span, relative to the first
/// element, in checked i128 so no stride product wraps; `None` when the view is empty.
pub fn extent(shape: &[usize], strides: &[isize], item: usize) -> Result<Option<(i128, i128)>> {
    if shape.contains(&0) {
        return Ok(None);
    }
    let wrap = || Error::Value(format!("view {shape:?} strides {strides:?} overflows"));
    let (mut lo, mut hi) = (0i128, item as i128);
    for (&n, &s) in shape.iter().zip(strides) {
        let far = (n as i128 - 1).checked_mul(s as i128).ok_or_else(wrap)?;
        lo = lo.checked_add(far.min(0)).ok_or_else(wrap)?;
        hi = hi.checked_add(far.max(0)).ok_or_else(wrap)?;
    }
    Ok(Some((lo, hi)))
}

/// Row-major byte strides of `shape`.
fn byte_strides(shape: &[usize], item: usize) -> Vec<isize> {
    c_strides(shape)
        .iter()
        .map(|&s| (s * item) as isize)
        .collect()
}

fn contiguous<'s>(axes: impl Iterator<Item = (&'s usize, &'s isize)>, item: usize) -> bool {
    let mut want = item as isize;
    let mut empty = false;
    let mut ok = true;
    for (&n, &s) in axes {
        empty |= n == 0;
        if n != 1 {
            ok &= s == want;
            want = want.saturating_mul(n as isize);
        }
    }
    ok || empty
}

/// Fill `dst` with `item`-byte elements of `src` from byte `at`, `step` bytes apart.
pub(super) fn copy_run(src: &[u8], at: isize, step: isize, item: usize, dst: &mut [u8]) {
    if step == item as isize {
        let at = at as usize;
        dst.copy_from_slice(&src[at..at + dst.len()]);
        return;
    }
    match item {
        1 => strided::<1>(src, at, step, dst),
        2 => strided::<2>(src, at, step, dst),
        4 => strided::<4>(src, at, step, dst),
        8 => strided::<8>(src, at, step, dst),
        16 => strided::<16>(src, at, step, dst),
        _ => {
            for (j, d) in dst.chunks_exact_mut(item).enumerate() {
                let a = (at + j as isize * step) as usize;
                d.copy_from_slice(&src[a..a + item]);
            }
        }
    }
}

// A fixed item size turns each element copy into one load and store.
fn strided<const N: usize>(src: &[u8], at: isize, step: isize, dst: &mut [u8]) {
    for (j, d) in dst.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let a = (at + j as isize * step) as usize;
        *d = src[a..a + N].try_into().unwrap_or([0; N]);
    }
}

#[cfg(test)]
#[path = "strided_tests.rs"]
mod tests;
