//! The bodies behind `ImageCore`'s data, affine and copy methods: input checks, the affine
//! matrix, the clone that the subject's copy-on-write and deep copies share.

use super::super::super::core::dtype::DType;
use super::super::super::core::geometry::Affine;
use super::super::super::sample::image::{check_ndim, stored_dtype};
use super::super::plane::{self, err};
use super::image::{ImageCore, PROTECTED, dict};
use super::ops::clone_tensor;
use super::tensor::torch;
use numpy::{PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::atomic::Ordering;

/// The affine array `a` as a 4x4 float64 matrix.
pub fn affine_of(a: &Bound<'_, PyAny>) -> PyResult<Affine> {
    let arr: PyReadonlyArray2<'_, f64> = match a.extract() {
        Ok(v) => v,
        Err(_) => a
            .py()
            .import("numpy")?
            .call_method1("asarray", (a, "float64"))?
            .extract()?,
    };
    plane::affine_of(&arr)
}

/// `tensor` checked and converted for adoption as an image's voxels (4-D, bool as uint8,
/// numpy uint16 widened as torchio does); NaNs warned about when the image asks for it.
pub fn checked_tensor<'py>(
    image: &Bound<'py, PyAny>,
    tensor: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = image.py();
    let t = torch(py)?;
    let mut v = if let Ok(a) = tensor.cast::<PyUntypedArray>() {
        // numpy uint16 widens as the owner does; torch's own uint16 is left to torch.
        let name: String = a.dtype().getattr("name")?.extract()?;
        let a = match DType::from_name(&name) {
            Some(d @ DType::U16) => a.call_method1("astype", (stored_dtype(d).name(),))?,
            _ => a.clone().into_any(),
        };
        t.call_method1("as_tensor", (a,))?
    } else if tensor.is_instance(&t.getattr("Tensor")?)? {
        tensor.clone()
    } else {
        return Err(PyTypeError::new_err(format!(
            "tensor must be a torch.Tensor or numpy array, not {}",
            tensor.get_type()
        )));
    };
    check_ndim(v.getattr("ndim")?.extract()?).map_err(err)?;
    if v.getattr("dtype")?.is(&t.getattr("bool")?) {
        v = v.call_method1("to", (t.getattr(stored_dtype(DType::Bool).name())?,))?;
    }
    let check = image
        .getattr("check_nans")
        .map(|c| c.is_truthy())
        .unwrap_or(Ok(false))?;
    if check
        && t.call_method1("isnan", (&v,))?
            .call_method0("any")?
            .is_truthy()?
    {
        let warnings = py.import("warnings")?;
        let category = py.import("builtins")?.getattr("RuntimeWarning")?;
        warnings.call_method1("warn", ("NaNs found in tensor", category, 3))?;
    }
    Ok(v)
}

/// `matrix` (None, a tensor or an array) as the 4x4 float64 array an image stores.
pub fn affine_matrix<'py>(matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = matrix.py();
    let np = py.import("numpy")?;
    let m = if matrix.is_none() {
        np.call_method1("eye", (4,))?
    } else if matrix.is_instance(&torch(py)?.getattr("Tensor")?)? {
        matrix.call_method0("numpy")?
    } else {
        matrix.clone()
    };
    let arr = m.cast::<PyUntypedArray>().map_err(|_| {
        PyTypeError::new_err(format!(
            "Affine must be a NumPy array, not {}",
            matrix.get_type()
        ))
    })?;
    if arr.shape() != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "Affine shape must be (4, 4), not {:?}",
            arr.shape()
        )));
    }
    arr.call_method1("astype", ("float64",))
}

/// A new image of the same class as `slf`: see `ImageCore::_plane_clone`.
pub fn clone<'py>(
    slf: &Bound<'py, ImageCore>,
    deep: bool,
    memo: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let cls = slf.get_type();
    let new = cls
        .call_method1("__new__", (&cls,))?
        .cast_into::<ImageCore>()?;
    let src = dict(slf)?;
    let dst = dict(&new)?;
    let copier = memo.map(|_| py.import("copy")).transpose()?;
    for (k, v) in src.iter() {
        let key: Option<String> = k.extract().ok();
        let value = match (key.as_deref(), &copier, memo) {
            (Some("data"), _, _) if deep && !v.is_none() => own_copy(&v)?,
            (Some("affine"), _, _) if !v.is_none() => v.call_method0("copy")?,
            (Some(k), Some(c), Some(m)) if !PROTECTED.contains(&k) => {
                c.call_method1("deepcopy", (&v, m))?
            }
            _ => v,
        };
        dst.set_item(k, value)?;
    }
    let attrs = slf.getattr("__dict__")?;
    let attrs = match (&copier, memo) {
        (Some(c), Some(m)) => c.call_method1("deepcopy", (&attrs, m))?,
        _ => attrs.call_method0("copy")?,
    };
    new.getattr("__dict__")?.call_method1("update", (attrs,))?;
    let me = new.get();
    me.loaded
        .store(slf.get().is_loaded_flag(), Ordering::Relaxed);
    me.set_shared(!deep && slf.get().is_loaded_flag());
    Ok(new.into_any())
}

/// A tensor with its own memory: a Rust buffer for a CPU tensor, torch's clone otherwise.
pub fn own_copy<'py>(t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let cpu = t.getattr("is_cpu")?.is_truthy()?;
    let grad = t.getattr("requires_grad")?.is_truthy()?;
    if cpu && !grad {
        clone_tensor(t)
    } else {
        t.call_method0("clone")
    }
}
