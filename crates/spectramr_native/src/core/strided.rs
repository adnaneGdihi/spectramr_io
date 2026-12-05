//! A borrowed strided array (numpy's shape, byte strides and item size over one buffer) and the
//! streaming gather the writers use: elements in C order of the view, a bounded chunk at a time.
//! Fortran order is C order of the axis-reversed view; a layout change is an axis permutation,
//! never a copy. Construction checks that every reachable element lies inside the buffer.
//!
//! Peak memory: one chunk (`publish::BUF`). No threads.

use super::error::{Error, Result};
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
        if !v.is_empty() {
            let (mut lo, mut hi) = (origin as i128, origin as i128);
            for (&n, &s) in v.shape.iter().zip(&v.strides) {
                let far = (n as i128 - 1) * s as i128;
                lo += far.min(0);
                hi += far.max(0);
            }
            if lo < 0 || hi + item as i128 > bytes.len() as i128 {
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
        let strides = c_strides(&shape, item);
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
        let mut seen = vec![false; self.shape.len()];
        let ok = axes.len() == seen.len()
            && axes
                .iter()
                .all(|&a| a < seen.len() && !std::mem::replace(&mut seen[a], true));
        if !ok {
            return Err(Error::Value(format!(
                "axes {axes:?} are not a permutation of {} axes",
                seen.len()
            )));
        }
        Ok(View {
            shape: axes.iter().map(|&a| self.shape[a]).collect(),
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
            ..self.clone()
        })
    }

    /// The view with its axes in reverse order: its C order is this view's Fortran order.
    pub fn reversed(&self) -> Self {
        let axes: Vec<usize> = (0..self.shape.len()).rev().collect();
        self.permuted(&axes).unwrap_or_else(|_| self.clone())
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
        let mut idx = vec![0usize; nd];
        let mut rest = start;
        for k in (0..nd).rev() {
            idx[k] = rest % self.shape[k];
            rest /= self.shape[k];
        }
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
            for k in (1..nd).rev() {
                if idx[k] < self.shape[k] {
                    break;
                }
                idx[k] = 0;
                idx[k - 1] += 1;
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

/// Row-major byte strides of `shape`.
pub fn c_strides(shape: &[usize], item: usize) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut acc = item as isize;
    for k in (0..shape.len()).rev() {
        s[k] = acc;
        acc = acc.saturating_mul(shape[k].max(1) as isize);
    }
    s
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

fn copy_run(src: &[u8], at: isize, step: isize, item: usize, dst: &mut [u8]) {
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
