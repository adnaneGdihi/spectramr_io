//! Complex sample vectors at known file offsets, decoded to complex64 `[line, channel, sample]`:
//! the pass shared by the raw readers whose index gives one offset per line and channel (Bruker, Philips).
//!
//! A vector is `samples` interleaved (real, imaginary) pairs of one stored number type. Integers
//! and doubles become the nearest float32. Neighbouring vectors are read in one pread of up to
//! [`BATCH`] bytes, and the lines are split over threads; the output does not depend on either.
//! Peak memory: the output plus one batch (or one vector, when longer) per thread.

use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::{Error, Result};
use super::reader::{Layout, Order};
use super::scoped_par;
use super::select::{Dim, Selector, out_shape, resolve};
use std::fs::File;
use std::os::unix::fs::FileExt;

const BATCH: u64 = 1 << 18;

/// How the numbers of a vector are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stored {
    pub dtype: DType,
    pub big_endian: bool,
    /// Complex samples per vector.
    pub samples: usize,
}

impl Stored {
    /// Bytes of one vector.
    pub fn bytes(&self) -> Option<u64> {
        (self.samples as u64).checked_mul(2 * self.dtype.size() as u64)
    }
}

/// A selection of the whole array `[line, channel, sample]`.
pub struct Picked {
    pub dims: [Dim; 3],
    shape: Vec<usize>,
}

impl Picked {
    pub fn new(sel: &Selector, full: [usize; 3]) -> Result<Self> {
        let dims = resolve(&sel.items, &full)?;
        Ok(Picked {
            shape: out_shape(&dims),
            dims: dims
                .try_into()
                .map_err(|_| Error::Value("a raw selection has three axes".into()))?,
        })
    }

    pub fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: self.shape.clone(),
            order: Order::C,
        }
    }
}

/// The selection `dims` (line, channel, sample) into `out`, complex64 in C order. `at(line,
/// channel)` is the byte offset of a vector; the caller has checked that every vector it names
/// lies in the file.
pub fn read(
    file: &File,
    stored: Stored,
    dims: [Dim; 3],
    at: impl Fn(usize, usize) -> u64 + Sync,
    out: &mut [u8],
) -> Result<()> {
    let per = dims[1].count * dims[2].count * 8;
    if out.len() != per * dims[0].count {
        return Err(Error::Value("output buffer has the wrong size".into()));
    }
    let len = stored
        .bytes()
        .ok_or_else(|| Error::Value("sample vector size overflows".into()))?;
    if out.is_empty() {
        return Ok(());
    }
    let threads = scoped_par::threads_for_bytes(out.len())?;
    scoped_par::try_for_each_run(out, per, threads, |first, run| {
        let wanted = |k: usize| {
            let (l, c) = (first + k / dims[1].count, k % dims[1].count);
            at(dims[0].at(l), dims[1].at(c))
        };
        let total = run.len() / per * dims[1].count;
        let mut raw = Vec::new();
        let mut done = 0;
        while done < total {
            // The batch grows while the next vector follows the last one read.
            let from = wanted(done);
            let mut n = 1;
            while done + n < total
                && (n as u64 + 1) * len <= BATCH
                && wanted(done + n) == from + n as u64 * len
            {
                n += 1;
            }
            raw.resize(n * len as usize, 0);
            file.read_exact_at(&mut raw, from)
                .map_err(|e| Error::Io(format!("read of {} bytes at {from}: {e}", raw.len())))?;
            if stored.big_endian {
                swap_in_place(&mut raw, stored.dtype.size());
            }
            let dst = &mut run[done * dims[2].count * 8..][..n * dims[2].count * 8];
            for (v, d) in raw
                .chunks_exact(len as usize)
                .zip(dst.chunks_exact_mut(dims[2].count * 8))
            {
                decode(stored.dtype, v, dims[2], d)?;
            }
            done += n;
        }
        Ok(())
    })
}

/// The samples `dim` of one native-endian vector.
fn decode(dtype: DType, v: &[u8], dim: Dim, dst: &mut [u8]) -> Result<()> {
    match dtype {
        DType::I16 => pairs(v, dim, dst, |b: [u8; 2]| f32::from(i16::from_ne_bytes(b))),
        DType::I32 => pairs(v, dim, dst, |b: [u8; 4]| i32::from_ne_bytes(b) as f32),
        DType::F32 => pairs(v, dim, dst, |b: [u8; 4]| f32::from_ne_bytes(b)),
        DType::F64 => pairs(v, dim, dst, |b: [u8; 8]| f64::from_ne_bytes(b) as f32),
        d => return Err(Error::Value(format!("internal: no raw samples of {d:?}"))),
    }
    Ok(())
}

fn pairs<const N: usize>(v: &[u8], dim: Dim, dst: &mut [u8], f: impl Fn([u8; N]) -> f32) {
    let (src, _) = v.as_chunks::<N>();
    let (dst, _) = dst.as_chunks_mut::<4>();
    if dim.is_unit() {
        let src = &src[2 * dim.start..][..2 * dim.count];
        for (o, &b) in dst.iter_mut().zip(src) {
            *o = f(b).to_ne_bytes();
        }
        return;
    }
    for (o, s) in dst.as_chunks_mut::<2>().0.iter_mut().zip(dim.indices()) {
        o[0] = f(src[2 * s]).to_ne_bytes();
        o[1] = f(src[2 * s + 1]).to_ne_bytes();
    }
}
