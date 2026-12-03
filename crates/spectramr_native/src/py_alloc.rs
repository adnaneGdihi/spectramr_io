//! Output arrays this extension hands to Python. They come from `numpy.zeros`, which raises
//! (ValueError for an impossible shape, MemoryError) where `PyArray::new`/`PyArray::zeros` get
//! NULL back and panic. Its calloc'd pages fault in under pread at half the cost of
//! `numpy.empty`'s reused heap pages (whole 36 MiB volume: 24 against 43 ms, measured
//! 2026-12-02), and no Rust slice ever covers uninitialised memory.

use numpy::{Element, PyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// A zero-filled array of `shape`, Fortran-ordered when `fortran`.
pub fn zeros<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
    fortran: bool,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let kw = PyDict::new(py);
    kw.set_item("order", if fortran { "F" } else { "C" })?;
    let arr = py
        .import("numpy")?
        .getattr("zeros")?
        .call((PyTuple::new(py, shape)?, numpy::dtype::<T>(py)), Some(&kw))?;
    Ok(arr.cast_into::<PyArrayDyn<T>>()?)
}

pub fn as_bytes<T>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: the element types here are plain old data; the byte view covers the same memory.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
}
