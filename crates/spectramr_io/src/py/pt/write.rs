//! `write_pt`: a payload of dicts, lists, tuples, numpy arrays, torch tensors and plain scalars as a
//! `torch.save` file. The payload is walked first, every leaf turned into a numpy array or a
//! Python scalar and refused by its key path when it is neither; only then is the file written
//! (GIL released), so a refused payload leaves nothing behind. A torch tensor off the host is
//! copied to it, and its path goes into the returned stamp.

use super::super::plane::{elem_of_descr, err};
use super::super::writers_files::borrow;
use crate::core::dtype::DType;
use crate::core::pt_dump::{Key, Node};
use crate::core::pt_list::{MAX_DEPTH, MAX_VISITS};
use crate::core::pt_write::{self, TensorRef};
use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use std::path::PathBuf;

/// One tensor leaf: the numpy array that holds its bytes, its element type and its key path.
struct Leaf<'py> {
    array: Bound<'py, PyAny>,
    dtype: Option<DType>,
    label: String,
}

struct Collect<'py> {
    leaves: Vec<Leaf<'py>>,
    copied: Vec<String>,
    strided: Vec<String>,
    visits: usize,
    numpy_scalar: Bound<'py, PyAny>,
    /// The `torch` module, when it is already imported (a torch tensor cannot exist otherwise).
    torch: Option<Bound<'py, PyModule>>,
}

fn label(path: &str) -> String {
    if path.is_empty() {
        "payload".into()
    } else {
        path.to_owned()
    }
}

fn join(path: &str, seg: &str) -> String {
    if path.is_empty() {
        seg.to_owned()
    } else {
        format!("{path}/{seg}")
    }
}

impl<'py> Collect<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let loaded = py.import("sys")?.getattr("modules")?;
        let torch = match loaded.get_item("torch") {
            Ok(m) => Some(m.cast_into::<PyModule>()?),
            Err(_) => None,
        };
        Ok(Collect {
            leaves: Vec::new(),
            copied: Vec::new(),
            strided: Vec::new(),
            visits: 0,
            numpy_scalar: py.import("numpy")?.getattr("generic")?,
            torch,
        })
    }

    fn leaf(
        &mut self,
        array: Bound<'py, PyAny>,
        dtype: Option<DType>,
        path: &str,
    ) -> PyResult<Node> {
        let contiguous = array
            .getattr("flags")?
            .getattr("c_contiguous")?
            .extract::<bool>()?;
        if !contiguous {
            self.strided.push(label(path));
        }
        self.leaves.push(Leaf {
            array,
            dtype,
            label: label(path),
        });
        Ok(Node::Tensor(self.leaves.len() - 1))
    }

    /// A torch tensor as a host numpy array: detached, off any device, conjugation resolved.
    fn torch_tensor(&mut self, t: &Bound<'py, PyAny>, path: &str) -> PyResult<Node> {
        let bad = |what: String| PyTypeError::new_err(format!("{}: {what}", label(path)));
        let mut t = t.call_method0("detach")?;
        let layout = t.getattr("layout")?.str()?.to_string();
        if layout != "torch.strided" {
            return Err(bad(format!(
                "a {layout} tensor cannot be written; densify it first"
            )));
        }
        if t.getattr("device")?.getattr("type")?.extract::<String>()? != "cpu" {
            self.copied.push(label(path));
            t = t.call_method0("cpu")?;
        }
        t = t
            .call_method0("resolve_conj")?
            .call_method0("resolve_neg")?;
        let name = t.getattr("dtype")?.str()?.to_string();
        let mut dtype = None;
        if name == "torch.bfloat16" {
            // numpy has no bfloat16: its 16-bit words are written under the bfloat16 storage class.
            let torch = self
                .torch
                .as_ref()
                .ok_or_else(|| bad("torch is not imported".into()))?;
            t = t.call_method1("view", (torch.getattr("int16")?,))?;
            dtype = Some(DType::BF16);
        }
        let array = t
            .call_method0("numpy")
            .map_err(|e| bad(format!("a {name} tensor cannot be written ({e})")))?;
        self.leaf(array, dtype, path)
    }

    fn numpy_array(&mut self, a: &Bound<'py, PyUntypedArray>, path: &str) -> PyResult<Node> {
        let descr = a.dtype();
        if elem_of_descr(&descr).is_none() {
            return Err(PyTypeError::new_err(format!(
                "{}: a numpy array of dtype {descr} cannot be written (bool and numeric dtypes only)",
                label(path)
            )));
        }
        let native = descr.is_native_byteorder() != Some(false);
        let array = if native {
            a.clone().into_any()
        } else {
            a.call_method1("astype", (descr.call_method1("newbyteorder", ("=",))?,))?
        };
        self.leaf(array, None, path)
    }

    fn walk(&mut self, o: &Bound<'py, PyAny>, path: &str, depth: usize) -> PyResult<Node> {
        if depth > MAX_DEPTH {
            return Err(PyValueError::new_err(format!(
                "{}: containers nest deeper than {MAX_DEPTH} or are cyclic",
                label(path)
            )));
        }
        self.visits += 1;
        if self.visits > MAX_VISITS {
            return Err(PyValueError::new_err(format!(
                "shared containers expand to more than {MAX_VISITS} values"
            )));
        }
        let here = label(path);
        if o.is_none() {
            return Ok(Node::None);
        }
        if o.is_instance_of::<PyBool>() {
            return Ok(Node::Bool(o.extract()?));
        }
        if o.is_instance_of::<PyInt>() {
            return o.extract::<i64>().map(Node::Int).map_err(|_| {
                PyValueError::new_err(format!("{here}: the int {o} does not fit 64 bits"))
            });
        }
        if o.is_instance_of::<PyFloat>() {
            return Ok(Node::Float(o.extract()?));
        }
        if o.is_instance_of::<PyString>() {
            return o.extract::<String>().map(Node::Str).map_err(|e| {
                PyValueError::new_err(format!("{here}: string is not valid UTF-8 ({e})"))
            });
        }
        if let Ok(d) = o.cast::<PyDict>() {
            let mut entries = Vec::with_capacity(d.len());
            for (k, v) in d.iter() {
                let (key, seg) = if k.is_instance_of::<PyString>() {
                    let s = k.extract::<String>()?;
                    (Key::Str(s.clone()), s)
                } else if k.is_instance_of::<PyInt>() && !k.is_instance_of::<PyBool>() {
                    let i = k.extract::<i64>().map_err(|_| {
                        PyValueError::new_err(format!(
                            "{here}: the int key {k} does not fit 64 bits"
                        ))
                    })?;
                    (Key::Int(i), i.to_string())
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "{here}: a dict key must be str or int, got {}",
                        k.get_type().name()?
                    )));
                };
                entries.push((key, self.walk(&v, &join(path, &seg), depth + 1)?));
            }
            return Ok(Node::Dict(entries));
        }
        let seq = |s: &mut Self, items: Vec<Bound<'py, PyAny>>| {
            items
                .iter()
                .enumerate()
                .map(|(i, x)| s.walk(x, &join(path, &i.to_string()), depth + 1))
                .collect::<PyResult<Vec<_>>>()
        };
        if let Ok(l) = o.cast::<PyList>() {
            return Ok(Node::List(seq(self, l.iter().collect())?));
        }
        if let Ok(t) = o.cast::<PyTuple>() {
            return Ok(Node::Tuple(seq(self, t.iter().collect())?));
        }
        if let Ok(a) = o.cast::<PyUntypedArray>() {
            return self.numpy_array(a, path);
        }
        if o.is_instance(&self.numpy_scalar)? {
            return self.walk(&o.call_method0("item")?, path, depth);
        }
        if let Some(torch) = &self.torch
            && o.is_instance(&torch.getattr("Tensor")?)?
        {
            return self.torch_tensor(o, path);
        }
        Err(PyTypeError::new_err(format!(
            "{here}: a {} cannot be written (dict, list, tuple, numpy array, torch tensor, str, \
             int, float, bool and None only)",
            o.get_type().name()?
        )))
    }
}

/// `torch.save(payload, path)`: the dict `payload` as a torch zip archive, published atomically.
/// Returns the stamp: `{"format", "archive", "bytes", "tensors", "device_copied": [key paths of
/// tensors copied from a device to the host], "made_contiguous": [key paths of strided leaves
/// written C-contiguous]}`.
#[pyfunction]
fn write_pt<'py>(
    py: Python<'py>,
    path: PathBuf,
    payload: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    if !payload.is_instance_of::<PyDict>() {
        return Err(PyTypeError::new_err(format!(
            "write_pt takes a dict payload, got {}",
            payload.get_type().name()?
        )));
    }
    let mut c = Collect::new(py)?;
    let root = c.walk(payload, "", 0)?;
    let borrowed = c
        .leaves
        .iter()
        .map(|l| borrow(&l.label, &l.array))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<TensorRef> = borrowed
        .iter()
        .zip(&c.leaves)
        .map(|(b, l)| TensorRef {
            view: &b.view,
            dtype: l.dtype.unwrap_or(b.dtype),
        })
        .collect();
    let stamp = py
        .detach(|| pt_write::write(&path, &root, &refs))
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("format", "torch_pt")?;
    d.set_item("archive", stamp.archive)?;
    d.set_item("bytes", stamp.bytes)?;
    d.set_item("tensors", stamp.tensors)?;
    d.set_item("device_copied", c.copied)?;
    d.set_item("made_contiguous", c.strided)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_pt, m)?)
}
