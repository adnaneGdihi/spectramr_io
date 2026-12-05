//! One batch key: `n` items written into consecutive slots of one caller-owned destination.
//!
//! Every item reaches its slot by a straight copy, a gather (pad, crop, index selection and
//! repeat are per-axis maps), a permutation, or a gather then a permutation. Equal-shape copies
//! of the whole batch go through `stack_threads`; gathers through `gather_bytes`. Each byte of
//! the output comes from one source byte or the fill, so the result is bitwise independent of
//! the thread count. Peak memory: the destination, plus one gathered item for a gather followed
//! by a permutation.

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::shape::numel;
use super::super::core::shape::permuted_shape;
use super::super::kernels::math::fill::Fill;
use super::super::kernels::math::gather::FILL;
use super::super::kernels::math::pad::{PadMode, pad_map};
use super::super::kernels::math::permute::permute_threads;
use super::super::kernels::math::stack::stack_threads;
use super::super::transforms::spatial::{gather_bytes, out_shape};
use num_complex::Complex;

/// Per-axis source indices; [`FILL`] writes the fill element.
pub type Maps = Vec<Vec<isize>>;

/// How one item reaches its slot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Place {
    /// The item read as this shape (same element count) before the maps.
    pub view: Option<Vec<usize>>,
    pub maps: Option<Maps>,
    pub perm: Option<Vec<usize>>,
}

impl Place {
    pub fn copy() -> Place {
        Place::default()
    }

    pub fn gather(maps: Maps) -> Place {
        Place {
            maps: Some(maps),
            ..Place::default()
        }
    }

    pub fn permute(perm: Vec<usize>) -> Place {
        Place {
            perm: Some(perm),
            ..Place::default()
        }
    }

    /// The item's shape after this placement.
    pub fn out_shape(&self, shape: &[usize]) -> Result<Vec<usize>> {
        let shape = self.view.as_deref().unwrap_or(shape);
        let s = self.maps.as_ref().map_or(shape.to_vec(), |m| out_shape(m));
        match &self.perm {
            Some(p) => permuted_shape(&s, p),
            None => Ok(s),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// One item's output shape; the destination is `(n, *slot)`, or `(n * slot[0], ..)` when
    /// `merge_leading` folds the first slot axis into the batch axis.
    pub slot: Vec<usize>,
    pub places: Vec<Place>,
    pub merge_leading: bool,
}

impl Column {
    /// Every item copied as it is.
    pub fn stacked(n: usize, shape: &[usize]) -> Column {
        Column {
            slot: shape.to_vec(),
            places: vec![Place::copy(); n],
            merge_leading: false,
        }
    }

    pub fn out_shape(&self) -> Vec<usize> {
        let n = self.places.len();
        match (self.merge_leading, self.slot.split_first()) {
            (true, Some((&first, rest))) => std::iter::once(n * first)
                .chain(rest.iter().copied())
                .collect(),
            _ => std::iter::once(n)
                .chain(self.slot.iter().copied())
                .collect(),
        }
    }

    pub fn has_fill(&self) -> bool {
        self.places.iter().any(|p| {
            p.maps
                .as_ref()
                .is_some_and(|m| m.iter().any(|a| a.contains(&FILL)))
        })
    }

    /// How many output elements the fill writes.
    pub fn fill_count(&self) -> usize {
        self.places
            .iter()
            .filter_map(|p| p.maps.as_ref())
            .map(|m| {
                let all: usize = m.iter().map(Vec::len).product();
                let kept: usize = m
                    .iter()
                    .map(|a| a.iter().filter(|&&i| i != FILL).count())
                    .product();
                all - kept
            })
            .sum()
    }
}

/// Maps padding `shape` by `widths` with a constant (`F.pad(mode="constant")`'s placement).
pub fn pad_maps(shape: &[usize], widths: &[(usize, usize)]) -> Result<Maps> {
    shape
        .iter()
        .zip(widths)
        .enumerate()
        .map(|(a, (&n, &(b, e)))| pad_map(n, b, e, PadMode::Constant, a))
        .collect()
}

/// The identity map of every axis of `shape`.
pub fn identity(shape: &[usize]) -> Maps {
    shape.iter().map(|&n| (0..n as isize).collect()).collect()
}

/// The bytes of `value` as one element of `dt`, cast as the owner's pad casts it.
pub fn fill_bytes(dt: DType, value: f64) -> Result<Vec<u8>> {
    fn one<T: Fill>(v: f64) -> Result<Vec<u8>> {
        let x = T::constant(v)?;
        // SAFETY: every `Fill` type is a padding-free plain value (integers, floats, their pairs).
        let b = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(&x).cast::<u8>(), size_of::<T>())
        };
        Ok(b.to_vec())
    }
    match dt {
        DType::Bool => one::<BoolByte>(value),
        DType::I8 => one::<i8>(value),
        DType::U8 => one::<u8>(value),
        DType::I16 => one::<i16>(value),
        DType::U16 => one::<u16>(value),
        DType::I32 => one::<i32>(value),
        DType::I64 => one::<i64>(value),
        DType::F16 => one::<F16>(value),
        DType::F32 => one::<f32>(value),
        DType::F64 => one::<f64>(value),
        DType::C64 => one::<Complex<f32>>(value),
        DType::C128 => one::<Complex<f64>>(value),
        d => Err(Error::Unsupported(format!(
            "padding {} items is not implemented natively",
            d.name()
        ))),
    }
}

fn permute_bytes(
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

fn place_into(
    p: &Place,
    src: &[u8],
    shape: &[usize],
    itemsize: usize,
    fill: &[u8],
    slot: &mut [u8],
    threads: usize,
) -> Result<()> {
    let shape = p.view.as_deref().unwrap_or(shape);
    match (&p.maps, &p.perm) {
        (None, None) => {
            if src.len() != slot.len() {
                return Err(Error::Value(format!(
                    "item of {} bytes for a slot of {}",
                    src.len(),
                    slot.len()
                )));
            }
            slot.copy_from_slice(src);
            Ok(())
        }
        (Some(m), None) => gather_bytes(src, itemsize, shape, m, fill, slot, threads),
        (None, Some(perm)) => permute_bytes(src, itemsize, shape, perm, slot, threads),
        (Some(m), Some(perm)) => {
            let mid = out_shape(m);
            let mut tmp = vec![0u8; numel(&mid, itemsize)? * itemsize];
            gather_bytes(src, itemsize, shape, m, fill, &mut tmp, threads)?;
            permute_bytes(&tmp, itemsize, &mid, perm, slot, threads)
        }
    }
}

/// Write `col` from `items` (each C-contiguous, of `shapes`) into `dst`.
pub fn write(
    col: &Column,
    items: &[&[u8]],
    shapes: &[&[usize]],
    itemsize: usize,
    fill: &[u8],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    let n = col.places.len();
    if items.len() != n || shapes.len() != n {
        return Err(Error::Value(format!(
            "{} items and {} shapes for a column of {n}",
            items.len(),
            shapes.len()
        )));
    }
    let slot = numel(&col.slot, itemsize)? * itemsize;
    let want = slot
        .checked_mul(n)
        .ok_or_else(|| Error::Value("batch size overflows".into()))?;
    if dst.len() != want {
        return Err(Error::Value(format!(
            "output holds {} bytes, the batch needs {want}",
            dst.len()
        )));
    }
    if col.places.iter().all(|p| *p == Place::copy()) {
        return stack_threads(items, dst, threads);
    }
    if slot == 0 {
        return Ok(());
    }
    let zero = vec![0u8; itemsize];
    let fill = if fill.is_empty() { &zero[..] } else { fill };
    for (k, out) in dst.chunks_exact_mut(slot).enumerate() {
        place_into(
            &col.places[k],
            items[k],
            shapes[k],
            itemsize,
            fill,
            out,
            threads,
        )?;
    }
    Ok(())
}

/// `(n, len)` bool rows: `valid[k]` ones, then zeros (an attention or padding mask).
pub fn prefix_mask(valid: &[usize], len: usize, dst: &mut [u8]) -> Result<()> {
    if dst.len() != valid.len() * len {
        return Err(Error::Value(format!(
            "mask holds {} bytes, {} rows of {len} need {}",
            dst.len(),
            valid.len(),
            valid.len() * len
        )));
    }
    if len == 0 {
        return Ok(());
    }
    for (row, &v) in dst.chunks_exact_mut(len).zip(valid) {
        let v = v.min(len);
        row[..v].fill(1);
        row[v..].fill(0);
    }
    Ok(())
}
