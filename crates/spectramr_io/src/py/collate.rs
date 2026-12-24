//! Bindings of `collate/` over torch tensors: the strategies of `data/collation/strategies.py`.
//!
//! A `collate_*` call walks the items with the GIL held (keys, lists, metadata: the only part
//! that touches Python), plans in Rust, and writes each tensor key with the GIL released, into a
//! new tensor or, when `out` names the key, into the caller's tensor: CPU, contiguous, the
//! planned dtype and shape, not overlapping an item. That is the slot a pinned ring will fill;
//! `collate_layout` returns the planned shapes and dtypes first. Items are read where they lie
//! (`tensor::readable`: CPU, no autograd; a non-contiguous item is made contiguous once).
//! Peak memory: the batch, beside the items.
//! Equivalence: the plan writes the bytes; nothing here changes them.

use super::super::collate::image::KeyPlan;
use super::super::core::dtype::DType;
use super::super::core::error::Result as CoreResult;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::classes::tensor::{View, alloc, alloc_empty, readable, torch, view};
use super::plane::{err, threads_of};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// The tensors of one batch key, read where they lie.
pub struct Src<'py> {
    /// Keeps every item alive while its bytes are borrowed.
    _held: Vec<Bound<'py, PyAny>>,
    pub views: Vec<View>,
    pub dtype: Bound<'py, PyAny>,
    pub dt: Option<DType>,
}

impl<'py> Src<'py> {
    /// `tensors` checked by `readable` and by the one stack check for a common dtype.
    pub fn of(tensors: &[Bound<'py, PyAny>], what: &str) -> PyResult<Src<'py>> {
        let held = tensors
            .iter()
            .map(|t| readable(t, what))
            .collect::<PyResult<Vec<_>>>()?;
        let views = held.iter().map(view).collect::<PyResult<Vec<_>>>()?;
        let names = held
            .iter()
            .map(|t| t.getattr("dtype")?.str()?.extract::<String>())
            .collect::<PyResult<Vec<_>>>()?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let same = vec![&views[0].shape; views.len()];
        stackable(Stacked::Tensors, &refs, &same).map_err(err)?;
        Ok(Src {
            dtype: held[0].getattr("dtype")?,
            dt: DType::from_torch_name(&names[0]),
            _held: held,
            views,
        })
    }

    pub fn shapes(&self) -> Vec<&[usize]> {
        self.views.iter().map(|v| v.shape.as_slice()).collect()
    }

    pub fn bytes(&self) -> Vec<&[u8]> {
        // SAFETY: `_held` keeps every tensor alive for the life of `self`.
        self.views.iter().map(|v| unsafe { v.bytes() }).collect()
    }

    pub fn itemsize(&self) -> usize {
        self.views[0].itemsize
    }

    /// The `DType` the planners need (padding, non-finite counts); others raise.
    pub fn dtype(&self) -> PyResult<DType> {
        self.dt
            .ok_or_else(|| PyTypeError::new_err(format!("{} is not collated natively", self.dtype)))
    }

    fn overlaps(&self, ptr: usize, n: usize) -> bool {
        self.views
            .iter()
            .any(|v| v.nbytes > 0 && n > 0 && ptr < v.ptr + v.nbytes && v.ptr < ptr + n)
    }
}

/// The caller's `out[key]`, checked to take `(dtype, shape)` without touching `src`'s items.
fn slot<'py>(
    t: &Bound<'py, PyAny>,
    key: &str,
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
    src: &[&Src<'py>],
) -> PyResult<(usize, usize)> {
    let py = t.py();
    let what = format!("out[{key:?}]");
    if !t.is_instance(&torch(py)?.getattr("Tensor")?)? || !t.getattr("is_cpu")?.is_truthy()? {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a CPU torch.Tensor"
        )));
    }
    let ok = t.call_method0("is_contiguous")?.is_truthy()?
        && !t.getattr("requires_grad")?.is_truthy()?
        && !t.call_method0("is_conj")?.is_truthy()?
        && !t.call_method0("is_neg")?.is_truthy()?
        && t.getattr("dtype")?.eq(dtype)?
        && t.getattr("shape")?.extract::<Vec<usize>>()? == shape;
    if !ok {
        return Err(PyValueError::new_err(format!(
            "{what} must be a contiguous {} tensor of shape {shape:?} without grad or a lazy \
             conj/neg flag",
            dtype.str()?
        )));
    }
    let v = view(t)?;
    if src.iter().any(|s| s.overlaps(v.ptr, v.nbytes)) {
        return Err(PyValueError::new_err(format!(
            "{what} overlaps an item of the batch"
        )));
    }
    Ok((v.ptr, v.nbytes))
}

/// The tensor of `key`: `out[key]` when given, else a new one; `write` fills it, GIL released.
pub fn emit<'py>(
    py: Python<'py>,
    out: Option<&Bound<'py, PyDict>>,
    key: &str,
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
    src: &[&Src<'py>],
    write: impl FnOnce(&mut [u8]) -> CoreResult<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(t) = out.map(|o| o.get_item(key)).transpose()?.flatten() else {
        return alloc(py, dtype, shape, write);
    };
    let (ptr, n) = slot(&t, key, dtype, shape, src)?;
    let dst: &mut [u8] = if n == 0 {
        &mut []
    } else {
        // SAFETY: `t` is a live contiguous CPU tensor of `n` bytes, disjoint from every item.
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, n) }
    };
    py.detach(|| write(dst)).map_err(err)?;
    Ok(t)
}

/// Refuse `out` keys the batch does not write as tensors (an unread buffer is a silent no-op).
pub fn all_written(out: Option<&Bound<'_, PyDict>>, written: &[String]) -> PyResult<()> {
    for k in out.into_iter().flat_map(|o| o.keys()) {
        let k: String = k.extract()?;
        if !written.contains(&k) {
            return Err(PyValueError::new_err(format!(
                "out names {k:?}, which this batch does not write as a tensor"
            )));
        }
    }
    Ok(())
}

pub fn shape_tuple<'py>(py: Python<'py>, s: &[usize]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, s)
}

/// `torch.stack(tensors)` with the GIL released, into `out["out"]` when given, else a new
/// uninitialised tensor in `dest` the stack fills.
pub fn stack_tensors<'py>(
    tensors: &[Bound<'py, PyAny>],
    out: Option<&Bound<'py, PyDict>>,
    threads: Option<usize>,
    dest: &super::classes::slab::Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(first) = tensors.first() else {
        return Err(PyValueError::new_err(
            "stack expects a non-empty list of tensors",
        ));
    };
    let src = Src::of(tensors, "a batch tensor")?;
    stackable(Stacked::Tensors, &[], &src.shapes()).map_err(err)?;
    let mut shape = vec![tensors.len()];
    shape.extend_from_slice(&src.views[0].shape);
    let t = threads_of(threads)?;
    let items = src.bytes();
    let write = |dst: &mut [u8]| super::super::kernels::math::stack::stack_threads(&items, dst, t);
    if out.is_none() {
        return alloc_empty(first.py(), &src.dtype, &shape, dest, write);
    }
    emit(first.py(), out, "out", &src.dtype, &shape, &[&src], write)
}

/// `torch.stack(tensors)` into the caller's `out` (the default walk's leaf with a buffer).
#[pyfunction]
#[pyo3(signature = (tensors, out, threads=None))]
fn collate_stack_into<'py>(
    tensors: Vec<Bound<'py, PyAny>>,
    out: Bound<'py, PyAny>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let d = PyDict::new(out.py());
    d.set_item("out", &out)?;
    stack_tensors(
        &tensors,
        Some(&d),
        threads,
        &super::classes::slab::Dest::new(false),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(collate_stack_into, m)?)?;
    super::collate_image::register(m)?;
    super::collate_sequence::register(m)?;
    super::collate_leaf::register(m)
}

fn reads(x: &View, y: &View) -> bool {
    x.ptr == y.ptr && x.nbytes == y.nbytes && x.shape == y.shape && x.itemsize == y.itemsize
}

/// Per `(key, items, plan)`, the earlier key it is stacked with: one whose items are, in every
/// sample, the same tensor bytes (a dataset link the samples kept) under the same plan, when
/// `out` gives the later key no buffer of its own. Equal values in separate buffers stay separate.
pub fn linked(
    keys: &[(&str, &Src<'_>, &KeyPlan)],
    out: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Option<usize>>> {
    let same = |(_, a, pa): &(&str, &Src<'_>, &KeyPlan),
                (_, b, pb): &(&str, &Src<'_>, &KeyPlan)| {
        Ok::<_, PyErr>(
            matches!(pa, KeyPlan::Tensor { .. })
                && pa == pb
                && a.dtype.eq(&b.dtype)?
                && a.views.len() == b.views.len()
                && a.views.iter().zip(&b.views).all(|(x, y)| reads(x, y)),
        )
    };
    let mut to: Vec<Option<usize>> = Vec::with_capacity(keys.len());
    for (i, k) in keys.iter().enumerate() {
        let own = match out {
            Some(o) => o.contains(k.0)?,
            None => false,
        };
        let mut root = None;
        for (j, r) in keys[..i].iter().enumerate().filter(|_| !own) {
            if to[j].is_none() && same(r, k)? {
                root = Some(j);
                break;
            }
        }
        to.push(root);
    }
    Ok(to)
}
