//! `Meta` values to and from Python, one owner for both directions and both conventions.
//!
//! Out: `As::Python` gives the plain object a transform's constructor takes back (history,
//! chain arguments, a dataset's `plain` stamps); `As::Tensor` gives a dataset stamp as the plane
//! serves it: ints and int lists as int64 tensors and float arrays as float32/float64 tensors
//! without a copy (`tensor::from_array`), bools as a torch bool tensor, text as `str`.
//! In: `strict` lifts a subject entry only when it is exactly a `str`, `bool`, 64-bit `int`,
//! `float`, `None`, a float32/float64 array or a flat list or tuple of the scalars (anything else
//! stays Python); otherwise a dataset entry value must be bool,
//! int, float, str, None, a list (or tuple) or str-keyed dict of those or a float32/float64 array,
//! and anything else raises.

use super::super::super::sample::Array;
use super::super::super::sample::subject::Meta;
use super::super::plane::err;
use super::tensor::{from_array, torch};
use numpy::{PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

/// Which Python form a `Meta` goes out as.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum As {
    Tensor,
    Python,
}

pub fn meta_out<'py>(py: Python<'py>, m: &Meta, to: As) -> PyResult<Bound<'py, PyAny>> {
    let each = |v: &[Meta]| {
        v.iter()
            .map(|x| meta_out(py, x, to))
            .collect::<PyResult<Vec<_>>>()
    };
    Ok(match (m, to) {
        (Meta::Str(s), _) => s.into_pyobject(py)?.into_any(),
        (Meta::None, _) => py.None().into_bound(py),
        (Meta::Bool(b), As::Tensor) => torch(py)?.getattr(intern!(py, "tensor"))?.call1((*b,))?,
        (Meta::Int(i), As::Tensor) => {
            from_array(py, Array::owned::<i64>(&[], vec![*i]).map_err(err)?)?
        }
        (Meta::List(v), As::Tensor) if v.iter().all(|m| matches!(m, Meta::Int(_))) => {
            let ints = v
                .iter()
                .filter_map(|m| if let Meta::Int(i) = m { Some(*i) } else { None })
                .collect();
            from_array(py, Array::owned::<i64>(&[v.len()], ints).map_err(err)?)?
        }
        (Meta::Floats { shape, values, f32 }, As::Tensor) => {
            let a = if *f32 {
                Array::owned(shape, values.iter().map(|&x| x as f32).collect())
            } else {
                Array::owned(shape, values.clone())
            };
            from_array(py, a.map_err(err)?)?
        }
        (other, As::Tensor) => {
            return Err(PyTypeError::new_err(format!(
                "a dataset stamps no {other:?} value"
            )));
        }
        (Meta::Int(v), As::Python) => v.into_pyobject(py)?.into_any(),
        (Meta::Float(v), As::Python) => v.into_pyobject(py)?.into_any(),
        (Meta::Bool(v), As::Python) => PyBool::new(py, *v).to_owned().into_any(),
        (Meta::List(v), As::Python) => PyList::new(py, each(v)?)?.into_any(),
        (Meta::Tuple(v), As::Python) => PyTuple::new(py, each(v)?)?.into_any(),
        (Meta::Floats { shape, values, f32 }, As::Python) => {
            if *f32 {
                let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
                numpy::PyArray1::from_vec(py, v)
                    .reshape(shape.clone())?
                    .into_any()
            } else {
                numpy::PyArray1::from_vec(py, values.clone())
                    .reshape(shape.clone())?
                    .into_any()
            }
        }
        (Meta::Map(v), As::Python) => {
            let d = PyDict::new(py);
            for (k, x) in v {
                d.set_item(k, meta_out(py, x, As::Python)?)?;
            }
            d.into_any()
        }
    })
}

/// A subject entry's exact scalar (`str`, `bool`, an `int` in int64, `float`), or `None`.
fn scalar(v: &Bound<'_, PyAny>) -> PyResult<Option<Meta>> {
    Ok(if v.is_none() {
        Some(Meta::None)
    } else if v.is_exact_instance_of::<PyString>() {
        Some(Meta::Str(v.extract()?))
    } else if v.is_exact_instance_of::<PyBool>() {
        Some(Meta::Bool(v.extract()?))
    } else if v.is_exact_instance_of::<PyInt>() {
        v.extract::<i64>().ok().map(Meta::Int)
    } else if v.is_exact_instance_of::<PyFloat>() {
        Some(Meta::Float(v.extract()?))
    } else {
        None
    })
}

/// A float32 or float64 numpy array as `Meta::Floats` (any other value: `None`); one owner for
/// the strict and the dataset lift.
fn float_array(v: &Bound<'_, PyAny>) -> PyResult<Option<Meta>> {
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let values = a.as_array().iter().map(|&x| f64::from(x)).collect();
        return Ok(Some(Meta::Floats {
            shape: a.shape().to_vec(),
            values,
            f32: true,
        }));
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let values = a.as_array().iter().copied().collect();
        return Ok(Some(Meta::Floats {
            shape: a.shape().to_vec(),
            values,
            f32: false,
        }));
    }
    Ok(None)
}

/// `strict`: a subject entry as the plane lifts it -- an exact scalar, `None`, a float32/float64
/// array, or a flat
/// `list` / `tuple` of exact scalars or `None` (as `Meta::List` / `Meta::Tuple`; a repetition
/// group's file tokens are text or `None`); `None` for anything
/// else, which the caller refuses by name.
pub fn meta_in(v: &Bound<'_, PyAny>, strict: bool) -> PyResult<Option<Meta>> {
    if strict {
        if v.is_none() {
            return Ok(Some(Meta::None));
        }
        let flat = |items: Vec<Bound<'_, PyAny>>| -> PyResult<Option<Vec<Meta>>> {
            items
                .iter()
                .map(scalar)
                .collect::<PyResult<Option<Vec<_>>>>()
        };
        if let Ok(l) = v.cast_exact::<PyList>() {
            return Ok(flat(l.iter().collect())?.map(Meta::List));
        }
        if let Ok(t) = v.cast_exact::<PyTuple>() {
            return Ok(flat(t.iter().collect())?.map(Meta::Tuple));
        }
        return Ok(scalar(v)?.or(float_array(v)?));
    }
    if v.is_none() {
        return Ok(Some(Meta::None));
    }
    if v.is_instance_of::<PyBool>() {
        return Ok(Some(Meta::Bool(v.extract()?)));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Some(Meta::Int(i)));
    }
    if v.is_instance_of::<PyFloat>() {
        return Ok(Some(Meta::Float(v.extract()?)));
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(Some(Meta::Str(s)));
    }
    if let Ok(d) = v.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, x) in d.iter() {
            let k: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err("a dataset entry dict has str keys only"))?;
            out.extend(meta_in(&x, false)?.map(|m| (k, m)));
        }
        return Ok(Some(Meta::Map(out)));
    }
    if let Ok(l) = v.cast::<PyList>() {
        let mut out = Vec::with_capacity(l.len());
        for x in l.iter() {
            out.extend(meta_in(&x, false)?);
        }
        return Ok(Some(Meta::List(out)));
    }
    // A plan spec's arrays are tuples (`plane_spec/canonical.py`); they read as the list.
    if let Ok(t) = v.cast::<PyTuple>() {
        let mut out = Vec::with_capacity(t.len());
        for x in t.iter() {
            out.extend(meta_in(&x, false)?);
        }
        return Ok(Some(Meta::List(out)));
    }
    if let Some(m) = float_array(v)? {
        return Ok(Some(m));
    }
    Err(PyTypeError::new_err(format!(
        "a dataset entry value is bool, int, float, str, None, a list, tuple or dict of those \
         or a float32/float64 array, got {}",
        v.get_type().name()?
    )))
}
