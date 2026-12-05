//! The bridge between torch tensors and the plane's buffers.
//!
//! In: a tensor is read where it lies. The binding checks it is a CPU tensor without autograd
//! (a native op would silently detach it), makes a non-contiguous one contiguous (torch's one
//! copy) and keeps a strong reference to it for the whole call, so its storage outlives the
//! borrowed byte slice the kernel reads with the GIL released.
//! Out: a kernel writes into a Rust `Vec` of the output's element type; the `Vec` moves into a
//! numpy array (rust-numpy's slice container owns it, the array references the container) and
//! `torch.from_numpy` wraps that array without a copy. The tensor's storage references the numpy
//! array, so the Rust allocation lives exactly as long as the last tensor or view of it. Torch
//! dtypes numpy lacks (bfloat16, bool as its bytes) are allocated as unsigned words of their size
//! and re-viewed with `Tensor.view(dtype)`, again without a copy.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::shape::numel;
use super::super::plane::err;
use num_complex::Complex;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{Element, IntoPyArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyModule;

static TORCH: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

pub fn torch(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    TORCH
        .get_or_try_init(py, || py.import("torch").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// A tensor's memory, valid while the caller holds the tensor.
pub struct View {
    pub ptr: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub itemsize: usize,
}

impl View {
    /// SAFETY: the caller holds a strong reference to the tensor that produced this view, and
    /// nothing resizes its storage during the call (torch only does so on `resize_`/`set_`).
    pub unsafe fn bytes(&self) -> &[u8] {
        if self.nbytes == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.nbytes) }
    }
}

/// `t` as a CPU, contiguous, autograd-free tensor the kernels may read (`what` names it).
pub fn readable<'py>(t: &Bound<'py, PyAny>, what: &str) -> PyResult<Bound<'py, PyAny>> {
    let py = t.py();
    if !t.is_instance(&torch(py)?.getattr("Tensor")?)? {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a torch.Tensor, not {}",
            t.get_type().name()?
        )));
    }
    if !t.getattr("is_cpu")?.is_truthy()? {
        return Err(PyValueError::new_err(format!(
            "{what} is on {}; the plane's host operations read CPU memory (move it with .cpu())",
            t.getattr("device")?.str()?
        )));
    }
    if t.getattr("requires_grad")?.is_truthy()? {
        return Err(PyValueError::new_err(format!(
            "{what} requires grad; a native operation would detach it (call .detach() first)"
        )));
    }
    if t.call_method0("is_contiguous")?.is_truthy()? {
        Ok(t.clone())
    } else {
        t.call_method0("contiguous")
    }
}

/// The memory of a tensor returned by [`readable`].
pub fn view(t: &Bound<'_, PyAny>) -> PyResult<View> {
    let shape: Vec<usize> = t.getattr("shape")?.extract()?;
    let itemsize: usize = t.call_method0("element_size")?.extract()?;
    let n = numel(&shape, itemsize).map_err(err)?;
    Ok(View {
        ptr: t.call_method0("data_ptr")?.extract()?,
        nbytes: n * itemsize,
        shape,
        itemsize,
    })
}

fn bytes_of<W>(v: &mut [W]) -> &mut [u8] {
    let n = std::mem::size_of_val(v);
    // SAFETY: every W used here is a plain number type without padding or invalid bit patterns,
    // so its storage is n initialised bytes; u8 has alignment 1.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n) }
}

fn make<'py, W: Element + Copy + Default + Send>(
    py: Python<'py>,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]) -> Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let n = numel(shape, std::mem::size_of::<W>()).map_err(err)?;
    let mut v: Vec<W> = Vec::new();
    v.try_reserve_exact(n).map_err(|_| {
        PyValueError::new_err(format!("cannot allocate an output of shape {shape:?}"))
    })?;
    v.resize(n, W::default());
    py.detach(|| fill(bytes_of(&mut v))).map_err(err)?;
    let arr = ArrayD::from_shape_vec(IxDyn(shape), v)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    torch(py)?.call_method1("from_numpy", (arr.into_pyarray(py),))
}

/// A new tensor of `dtype` (a torch dtype) and `shape`, its bytes written by `fill` with the GIL
/// released.
pub fn alloc<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]) -> Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let name = dtype.str()?.to_string();
    let t = match name.as_str() {
        "torch.float32" => make::<f32>(py, shape, fill)?,
        "torch.float64" => make::<f64>(py, shape, fill)?,
        "torch.complex64" => make::<Complex<f32>>(py, shape, fill)?,
        "torch.complex128" => make::<Complex<f64>>(py, shape, fill)?,
        "torch.float16" => make::<F16>(py, shape, fill)?,
        "torch.int64" => make::<i64>(py, shape, fill)?,
        "torch.int32" => make::<i32>(py, shape, fill)?,
        "torch.int16" => make::<i16>(py, shape, fill)?,
        "torch.int8" => make::<i8>(py, shape, fill)?,
        "torch.uint8" => make::<u8>(py, shape, fill)?,
        _ => {
            let size: usize = dtype.getattr("itemsize")?.extract()?;
            let raw = match size {
                1 => make::<u8>(py, shape, fill)?,
                2 => make::<u16>(py, shape, fill)?,
                4 => make::<u32>(py, shape, fill)?,
                8 => make::<u64>(py, shape, fill)?,
                n => {
                    return Err(err(Error::Unsupported(format!(
                        "{name}: {n}-byte elements"
                    ))));
                }
            };
            raw.call_method1("view", (dtype,))?
        }
    };
    Ok(t)
}
