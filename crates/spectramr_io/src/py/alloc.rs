//! Output arrays this extension hands to Python. They come from `numpy.zeros`, or `numpy.empty`
//! for a reader that writes every byte (`Reader::WRITES_EVERY_BYTE`); both raise (ValueError for
//! an impossible shape, MemoryError) where `PyArray::new`/`PyArray::zeros` get NULL back and panic.
//! `numpy.zeros`' calloc'd pages fault in under the decode with no fill pass. An uninitialised
//! array is only ever viewed as `MaybeUninit<u8>` (`py/read.rs::fill_new_uninit`).

use numpy::{Element, PyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// A zero-filled array of `shape`, Fortran-ordered when `fortran`.
pub fn zeros<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
    fortran: bool,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    new_with::<T>(py, "zeros", shape, fortran)
}

/// An uninitialised array, for a decode that writes every element before anything reads it.
pub fn empty<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
    fortran: bool,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    new_with::<T>(py, "empty", shape, fortran)
}

fn new_with<'py, T: Element>(
    py: Python<'py>,
    ctor: &str,
    shape: &[usize],
    fortran: bool,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let kw = PyDict::new(py);
    kw.set_item("order", if fortran { "F" } else { "C" })?;
    let arr = py
        .import("numpy")?
        .getattr(ctor)?
        .call((PyTuple::new(py, shape)?, numpy::dtype::<T>(py)), Some(&kw))?;
    Ok(arr.cast_into::<PyArrayDyn<T>>()?)
}

/// The bytes of a numpy array's elements.
///
/// # Safety
/// Every byte written through the view must leave a valid `T` (a `bool` may only hold 0 or 1).
pub unsafe fn as_bytes<T>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: the byte view covers exactly the memory of `s`, which the caller keeps valid.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
}

/// Binds `$T` to the numpy element type of a core `DType` for the body.
macro_rules! with_dtype {
    ($dtype:expr, $T:ident => $body:expr) => {{
        use $crate::core::dtype::for_dtype; // codespell:ignore
        for_dtype!($dtype, $T => $body, [
            Bool as bool, I8, U8, I16, U16, I32, U32, I64, U64, F16, F32, F64, C64, C128,
        ], else Err(pyo3::exceptions::PyTypeError::new_err("bfloat16 is not a file dtype")))
    }};
}
pub(super) use with_dtype;
