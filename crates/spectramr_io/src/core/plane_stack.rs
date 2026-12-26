//! Images stored as uncompressed planes, each with its own slope and intercept (Bruker `2dseq`,
//! Philips `.rec`): the selection as stored, or `stored * slope + intercept` in float32 or
//! float64 (two rounded f64 operations, then the cast, as numpy). Only the selected planes are read,
//! each whole, and split over threads. Peak memory: the output plus two planes per thread.

use super::cast_kernel::cast_bytes;
use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::{Error, Result};
use super::scoped_par;
use super::select::{Dim, gather};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// What the reader returns: the stored numbers, or the rescaled ones in a float type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Values {
    Stored,
    F32,
    F64,
}

impl Values {
    /// `rescale` and `float_dtype` of the Python readers.
    pub fn parse(rescale: bool, float_dtype: Option<&str>) -> Result<Self> {
        match (rescale, float_dtype) {
            (true, None | Some("float64")) => Ok(Values::F64),
            (true, Some("float32")) => Ok(Values::F32),
            (true, Some(d)) => Err(Error::Value(format!(
                "float_dtype must be \"float32\" or \"float64\", got {d:?}"
            ))),
            (false, None) => Ok(Values::Stored),
            (false, Some(_)) => Err(Error::Value(
                "float_dtype applies to rescaled values; drop it or pass rescale=True".into(),
            )),
        }
    }

    pub fn dtype(self, stored: DType) -> DType {
        match self {
            Values::Stored => stored,
            Values::F32 => DType::F32,
            Values::F64 => DType::F64,
        }
    }
}

/// The stored planes: `shape` is the whole array, first axis fastest, and a plane is its first
/// `min(2, ndim - 1)` axes.
pub struct Planes<'a> {
    pub file: &'a File,
    pub dtype: DType,
    pub big_endian: bool,
    pub shape: &'a [usize],
}

impl Planes<'_> {
    fn inner(&self) -> usize {
        2.min(self.shape.len() - 1)
    }

    /// The selection `dims` into `out` (Fortran order). `at(p)` is the byte offset of plane `p`, whose number
    /// counts the outer axes first axis fastest, and `scale(p)` its slope and intercept; the caller has
    /// checked that every plane lies in the file.
    pub fn read(
        &self,
        dims: &[Dim],
        values: Values,
        at: impl Fn(usize) -> u64 + Sync,
        scale: impl Fn(usize) -> (f64, f64) + Sync,
        out: &mut [u8],
    ) -> Result<()> {
        let k = self.inner();
        let size = self.dtype.size();
        let elem = values.dtype(self.dtype).size();
        let picked: usize = dims[..k].iter().map(|d| d.count).product();
        let count: usize = dims[k..].iter().map(|d| d.count).product();
        if out.len() != picked * count * elem {
            return Err(Error::Value("output buffer has the wrong size".into()));
        }
        if out.is_empty() {
            return Ok(());
        }
        let whole = dims[..k]
            .iter()
            .zip(self.shape)
            .all(|(d, &n)| d.count == n && d.start == 0 && d.is_unit());
        let shape_c: Vec<usize> = self.shape[..k].iter().rev().copied().collect();
        let dims_c: Vec<Dim> = dims[..k].iter().rev().copied().collect();
        let bytes = shape_c.iter().product::<usize>() * size;
        let threads = scoped_par::threads_for_bytes(bytes.saturating_mul(count))?;
        scoped_par::try_for_each_run(out, picked * elem, threads, |first, run| {
            let mut raw = vec![0u8; bytes];
            let mut part = vec![0u8; if whole { 0 } else { picked * size }];
            for (i, dst) in run.chunks_exact_mut(picked * elem).enumerate() {
                let p = self.plane(&dims[k..], first + i);
                self.file
                    .read_exact_at(&mut raw, at(p))
                    .map_err(|e| Error::Io(format!("read of image plane {p}: {e}")))?;
                let src = if whole {
                    &mut raw
                } else {
                    pick(&raw, size, &shape_c, &dims_c, &mut part)?;
                    &mut part
                };
                if self.big_endian && size > 1 {
                    swap_in_place(src, size);
                }
                match values {
                    Values::Stored => dst.copy_from_slice(src),
                    Values::F32 => {
                        rescale::<f32, 4>(self.dtype, src, scale(p), dst, f32::to_ne_bytes)?
                    }
                    Values::F64 => {
                        rescale::<f64, 8>(self.dtype, src, scale(p), dst, f64::to_ne_bytes)?
                    }
                }
            }
            Ok(())
        })
    }

    /// The stored plane that the `i`-th selected one is.
    fn plane(&self, outer: &[Dim], mut i: usize) -> usize {
        let (mut p, mut stride) = (0, 1);
        for (d, n) in outer.iter().zip(&self.shape[self.inner()..]) {
            p += d.at(i % d.count) * stride;
            i /= d.count;
            stride *= n;
        }
        p
    }
}

fn pick(raw: &[u8], size: usize, shape: &[usize], dims: &[Dim], out: &mut [u8]) -> Result<()> {
    match size {
        1 => gather(raw, shape, dims, out),
        2 => gather(raw.as_chunks::<2>().0, shape, dims, out.as_chunks_mut().0),
        4 => gather(raw.as_chunks::<4>().0, shape, dims, out.as_chunks_mut().0),
        8 => gather(raw.as_chunks::<8>().0, shape, dims, out.as_chunks_mut().0),
        n => return Err(Error::Value(format!("internal: no {n}-byte pixels"))),
    }
    Ok(())
}

fn rescale<D: super::cast_kernel::Dst, const N: usize>(
    dtype: DType,
    src: &[u8],
    scale: (f64, f64),
    dst: &mut [u8],
    bytes: impl Fn(D) -> [u8; N],
) -> Result<()> {
    let mut v = vec![D::default(); dst.len() / N];
    super::super::by_src!(dtype, S => {
        cast_bytes::<S, D>(src, false, &mut v, (0, 0), Some(scale));
    }, _ => return Err(Error::Value(format!("internal: no pixels of {dtype:?}"))));
    for (o, x) in dst.as_chunks_mut::<N>().0.iter_mut().zip(v) {
        *o = bytes(x);
    }
    Ok(())
}
