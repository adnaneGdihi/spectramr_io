//! A numpy array of any strides borrowed for the encoders, never copied: its bytes as a
//! `strided::View` checked against the memory that owns them, its element type and byte order.

use super::alloc::with_dtype;
use super::core::dtype::DType;
use super::core::npy_writer::Elem;
use super::core::strided::{View, extent};
use super::plane::{elem_of_descr, err};
use numpy::{PyArrayDescrMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// A borrowed numpy array: its bytes, element type and byte order. `_lock` holds numpy's shared
/// borrow (native byte order; rust-numpy cannot borrow a big-endian array), so no Rust writer
/// mutates it while the GIL is released.
pub struct Borrowed<'a> {
    pub view: View<'a>,
    pub dtype: DType,
    pub big: bool,
    _lock: Box<dyn Held + 'a>,
}

/// A numpy array borrowed for an `.npy`. `_lock` is numpy's shared borrow; rust-numpy has no text
/// element to lock, so only the caller keeps a text array unchanged during the write.
pub struct BorrowedNpy<'a> {
    pub view: View<'a>,
    pub elem: Elem,
    _lock: Option<Box<dyn Held + 'a>>,
}

trait Held {}
impl<T> Held for T {}

fn lock<'py>(obj: &Bound<'py, PyAny>, dtype: DType) -> PyResult<Box<dyn Held + 'py>> {
    with_dtype!(dtype, T => {
        let r = obj.extract::<PyReadonlyArrayDyn<'py, T>>()?;
        Ok(Box::new(r) as Box<dyn Held + 'py>)
    })
}

/// `(address, length)` of the memory that owns the array's bytes: the first array up the `base`
/// chain that owns its data, or the buffer a non-array base exports (an object without one, as
/// `as_strided`'s interface holder, is passed through by its own `base`). Where the chain names no
/// owner (foreign memory, a torch tensor's), the last array on it is the bound: its creator set
/// its extent, and every numpy view of it, `as_strided`'s included, hangs below it.
fn owner_range(a: &Bound<'_, PyUntypedArray>) -> PyResult<(usize, usize)> {
    let mut cur = a.clone().into_any();
    let mut last = a.clone();
    loop {
        if let Ok(arr) = cur.cast::<PyUntypedArray>() {
            // SAFETY: a live ndarray's struct is valid to read under the GIL.
            let data = unsafe { (*arr.as_array_ptr()).fields.data } as usize;
            if arr
                .getattr("flags")?
                .getattr("owndata")?
                .extract::<bool>()?
            {
                return Ok((data, arr.getattr("nbytes")?.extract()?));
            }
            last = arr.clone();
            let base = arr.getattr("base")?;
            if base.is_none() {
                break;
            }
            cur = base;
            continue;
        }
        if let Ok(b) = PyUntypedBuffer::get(&cur) {
            return Ok((b.buf_ptr() as usize, b.len_bytes()));
        }
        match cur.getattr("base") {
            Ok(base) if !base.is_none() => cur = base,
            _ => break,
        }
    }
    // SAFETY: as above.
    let data = unsafe { (*last.as_array_ptr()).fields.data } as i128;
    let item = last.dtype().itemsize();
    let reach = extent(last.shape(), last.strides(), item).map_err(err)?;
    Ok(reach.map_or((0, 0), |(lo, hi)| {
        ((data + lo).max(0) as usize, (hi - lo) as usize)
    }))
}

/// Borrow `obj` (a numpy array) without copying; the caller keeps `obj` alive. Raises when its
/// strides overflow or reach outside the memory that owns it.
pub fn borrow<'a, 'py>(name: &str, obj: &'a Bound<'py, PyAny>) -> PyResult<Borrowed<'a>> {
    let descr = untyped(name, obj)?.dtype();
    let dtype = elem_of_descr(&descr).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{name} has dtype {descr}; the writers take bool and numeric dtypes only"
        ))
    })?;
    let big = descr.is_native_byteorder() == Some(false);
    // A big-endian array is borrowed through a native-order view of the same memory.
    let held = match big {
        true => obj.call_method1("view", (descr.call_method1("newbyteorder", ("=",))?,))?,
        false => obj.clone(),
    };
    let _lock = lock(&held, dtype)?;
    Ok(Borrowed {
        view: view_of(name, obj)?,
        dtype,
        big,
        _lock,
    })
}

/// [`borrow`] for an `.npy`, which also takes text.
pub fn borrow_npy<'a>(name: &str, obj: &'a Bound<'_, PyAny>) -> PyResult<BorrowedNpy<'a>> {
    let descr = untyped(name, obj)?.dtype();
    let size = descr.itemsize();
    if matches!(descr.kind(), b'U' | b'S') && size > 0 {
        return Ok(BorrowedNpy {
            view: view_of(name, obj)?,
            elem: Elem::text(descr.getattr("str")?.extract()?, size),
            _lock: None,
        });
    }
    let b = borrow(name, obj)?;
    Ok(BorrowedNpy {
        view: b.view,
        elem: Elem::numeric(b.dtype, b.big).map_err(err)?,
        _lock: Some(b._lock),
    })
}

fn untyped<'a, 'py>(
    name: &str,
    obj: &'a Bound<'py, PyAny>,
) -> PyResult<&'a Bound<'py, PyUntypedArray>> {
    obj.cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))
}

/// The bytes of `obj`'s elements, checked to lie inside the memory that owns them.
fn view_of<'a>(name: &str, obj: &'a Bound<'_, PyAny>) -> PyResult<View<'a>> {
    let a = untyped(name, obj)?;
    let item = a.dtype().itemsize();
    let (shape, strides) = (a.shape().to_vec(), a.strides().to_vec());
    // SAFETY: a live ndarray's struct is valid to read under the GIL.
    let data = unsafe { (*a.as_array_ptr()).fields.data } as usize;
    let (lo, span) = match extent(&shape, &strides, item).map_err(err)? {
        None => (0i128, 0usize),
        Some((lo, hi)) => {
            let start = data as i128 + lo;
            let outside = || {
                PyValueError::new_err(format!(
                    "{name}: shape {shape:?} strides {strides:?} reach outside the array's memory"
                ))
            };
            let span = usize::try_from(hi - lo)
                .ok()
                .filter(|&n| n <= isize::MAX as usize && start >= 0)
                .ok_or_else(outside)?;
            let (own, len) = owner_range(a)?;
            if start < own as i128 || start + span as i128 > own as i128 + len as i128 {
                return Err(outside());
            }
            (lo, span)
        }
    };
    // SAFETY: `[data + lo, data + lo + span)` is the checked extent of every element; it lies
    // inside the owning array's or exporter's memory, or, where numpy names no owner, inside the
    // extent the outermost array's creator set (checked above). `obj` outlives `'a` and the bytes
    // are only read, under the caller's shared rust-numpy borrow of that memory (numeric dtypes, either byte order), which
    // refuses a concurrent mutable borrow from Rust. It cannot stop Python code in another thread
    // writing the array while the GIL is released: callers must not mutate an array they pass
    // to a writer until the call returns.
    let bytes = unsafe {
        if span == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts((data as i128 + lo) as usize as *const u8, span)
        }
    };
    View::new(bytes, (-lo) as usize, shape, strides, item).map_err(err)
}
