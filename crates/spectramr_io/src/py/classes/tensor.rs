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
//! Batch buffers (the collate's stacks) are instead `torch.empty`, optionally page-locked from
//! torch's caching host allocator, and written once in place (`alloc_empty`): no zero pass, no
//! second copy to pin, 64-byte aligned.

use super::super::super::core::dtype::DType;
use super::super::super::core::dtype::{Sample, as_bytes_mut};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::shape::numel;
use super::super::super::sample::array::{Array, Data};
use super::super::alloc;
use super::super::plane::err;
use num_complex::Complex;
use numpy::{Element, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyModule;

static TORCH: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
static FROM_NUMPY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

pub fn torch(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    TORCH
        .get_or_try_init(py, || py.import("torch").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// `torch.from_numpy`, looked up once.
fn from_numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    FROM_NUMPY
        .get_or_try_init(py, || torch(py)?.getattr("from_numpy").map(Bound::unbind))
        .map(|f| f.bind(py))
}

/// A tensor's memory, valid while the caller holds the tensor.
pub struct View {
    pub ptr: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub itemsize: usize,
}

impl View {
    /// SAFETY: the caller holds a strong reference to the tensor that produced this view for as
    /// long as the slice lives, and nothing resizes its storage meanwhile (torch only does so on
    /// `resize_`/`set_`). An empty tensor may have a null `data_ptr`, so it is never read.
    pub unsafe fn bytes<'a>(&self) -> &'a [u8] {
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

fn make<'py, W: Element + Sample>(
    py: Python<'py>,
    shape: &[usize],
    fill: impl FnOnce(&mut [u8]) -> Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    numel(shape, std::mem::size_of::<W>()).map_err(err)?;
    let arr = alloc::zeros::<W>(py, shape, false)?;
    {
        let mut w = arr.readwrite();
        let dst = w
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bytes = as_bytes_mut(dst);
        py.detach(|| fill(bytes)).map_err(err)?;
    }
    from_numpy(py)?.call1((arr,))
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
    let t = match DType::from_torch_name(&name) {
        Some(DType::F32) => make::<f32>(py, shape, fill)?,
        Some(DType::F64) => make::<f64>(py, shape, fill)?,
        Some(DType::C64) => make::<Complex<f32>>(py, shape, fill)?,
        Some(DType::C128) => make::<Complex<f64>>(py, shape, fill)?,
        Some(DType::F16) => make::<F16>(py, shape, fill)?,
        Some(DType::I64) => make::<i64>(py, shape, fill)?,
        Some(DType::I32) => make::<i32>(py, shape, fill)?,
        Some(DType::I16) => make::<i16>(py, shape, fill)?,
        Some(DType::I8) => make::<i8>(py, shape, fill)?,
        Some(DType::U8) => make::<u8>(py, shape, fill)?,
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

/// A new uninitialised tensor of `dtype` and `shape` from torch's allocator, every byte written
/// by `fill` with the GIL released; `fill` must write every byte. With `pin` it comes from torch's
/// caching host allocator (page-locked, reused without faulting, raises where CUDA is absent);
/// without, from the CPU allocator. Both are 64-byte aligned.
pub fn alloc_empty<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
    pin: bool,
    fill: impl FnOnce(&mut [u8]) -> Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = pyo3::types::PyDict::new(py);
    kw.set_item("dtype", dtype)?;
    kw.set_item("pin_memory", pin)?;
    let shape_t = pyo3::types::PyTuple::new(py, shape)?;
    let t = torch(py)?.getattr("empty")?.call((shape_t,), Some(&kw))?;
    let v = view(&t)?;
    let dst: &mut [u8] = if v.nbytes == 0 {
        &mut []
    } else {
        // SAFETY: `t` is a new contiguous CPU tensor of `v.nbytes` bytes that nothing else
        // references until it is returned; the bound `t` keeps it alive across the fill.
        unsafe { std::slice::from_raw_parts_mut(v.ptr as *mut u8, v.nbytes) }
    };
    py.detach(|| fill(dst)).map_err(err)?;
    Ok(t)
}

fn moved<'py, T: Element>(
    py: Python<'py>,
    v: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    // ndarray gives an empty array all-zero strides; numpy's reshape gives C strides.
    if v.is_empty() {
        let arr = numpy::PyArray1::from_vec(py, v).reshape(shape)?;
        return from_numpy(py)?.call1((arr,));
    }
    let a = numpy::ndarray::ArrayD::from_shape_vec(numpy::IxDyn(shape), v)
        .map_err(|e| PyValueError::new_err(format!("{shape:?}: {e}")))?;
    from_numpy(py)?.call1((numpy::PyArray::from_owned_array(py, a),))
}

/// A tensor over an owned array's buffer (moved into numpy, then `torch.from_numpy`: no copy);
/// bfloat16 is moved as its 16-bit words and re-viewed.
pub fn from_array<'py>(py: Python<'py>, a: Array<'static>) -> PyResult<Bound<'py, PyAny>> {
    let shape = a.shape().to_vec();
    let a = a.into_owned();
    macro_rules! go {
        ($c:expr) => {
            moved(py, $c.into_owned(), &shape)
        };
    }
    match a.into_data() {
        Data::I8(c) => go!(c),
        Data::U8(c) => go!(c),
        Data::I16(c) => go!(c),
        Data::U16(c) => go!(c),
        Data::I32(c) => go!(c),
        Data::U32(c) => go!(c),
        Data::I64(c) => go!(c),
        Data::U64(c) => go!(c),
        Data::F16(c) => go!(c),
        Data::F32(c) => go!(c),
        Data::F64(c) => go!(c),
        Data::C64(c) => go!(c),
        Data::C128(c) => go!(c),
        Data::BF16(c) => {
            let mut v = std::mem::ManuallyDrop::new(c.into_owned());
            // SAFETY: `BF16` is `repr(transparent)` over `u16`: same size, alignment and bits;
            // the allocation moves into the new Vec, which frees it with the same layout.
            let words =
                unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<u16>(), v.len(), v.capacity()) };
            moved(py, words, &shape)?.call_method1("view", (torch(py)?.getattr("bfloat16")?,))
        }
    }
}
