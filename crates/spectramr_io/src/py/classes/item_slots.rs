//! A loader pass's `collate_fn` call (`plane_item_pass(..., collate=f)`), and with `out_slots`
//! the batch written straight into its slab.
//!
//! Without `out_slots` the batch is `f(samples)`, pinned with `pin` one distinct storage at a
//! time (`spectramr_io.transfer.pin_batch`): two host writes per byte. With `out_slots`,
//! `f.layout(samples)` names each tensor key's `(shape, dtype)`; every key is carved from one slab
//! of the batch (`slab::Dest`, page-locked with `pin`, pageable without), contiguous, at an offset
//! from the slab base that is a multiple of `SLAB_ALIGN` (so of every itemsize), no two views
//! overlapping; then `f(samples, out=views)` writes them: one host write. Every layout key of the
//! batch `f` returns must be its view (address, shape, strides, dtype), else the pass raises: a
//! collate that ignored `out` would hand back the second copy this path exists to remove. Keys
//! outside the layout are pinned as without `out_slots` (a batch with none skips `pin_batch`);
//! `pin_batch` leaves the slab's views alone, so a key that views a slot stays an alias of it.
//! `out_slots` is meant for `pin=True`: pageable, every batch allocates a fresh slab and the
//! write saves nothing over a plain stack.
//!
//! Lifetime: each batch has its own slab, allocated when it is collated, and nothing here keeps
//! or reuses one. Its memory goes back to torch's allocator only when the batch's last tensor is
//! freed (pinned: and once the H2D copies recorded on it have completed), so no slot is written
//! while a batch that holds it, or any view of it, is alive.
//! Equivalence: the collate writes the same bytes; only their addresses change.

use super::applied::{Applied, Mode};
use super::slab::{Dest, SLAB_ALIGN, slab_bytes};
use super::slot_check::{Slot, check_spans, has_foreign_tensor, written_in_place};
use super::tensor::torch;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// How a pass calls its `collate_fn`.
pub struct Slots {
    pub pin: bool,
    /// `torch.dtype` and `torch.Tensor`, looked up once per pass; Some with `out_slots`.
    classes: Option<(Py<PyAny>, Py<PyAny>)>,
}

impl Slots {
    pub fn new(py: Python<'_>, pin: bool, out_slots: bool) -> PyResult<Self> {
        let classes = if out_slots {
            let t = torch(py)?;
            Some((t.getattr("dtype")?.unbind(), t.getattr("Tensor")?.unbind()))
        } else {
            None
        };
        Ok(Self { pin, classes })
    }
}

/// Refuse `out_slots` at pass creation unless the collate is a `collate_fn` with a `layout`.
pub fn check(collate: Option<&Bound<'_, PyAny>>, out_slots: bool) -> PyResult<()> {
    if !out_slots {
        return Ok(());
    }
    let Some(f) = collate else {
        return Err(PyValueError::new_err(
            "out_slots=True needs a collate_fn: the native collate (collate=None) already \
             writes the batch into its slab",
        ));
    };
    if !f.hasattr("layout")? || !f.getattr("layout")?.is_callable() {
        return Err(PyTypeError::new_err(format!(
            "out_slots=True needs a collate_fn with layout(samples); {} has none",
            f.get_type().name()?
        )));
    }
    Ok(())
}

/// `spectramr_io.transfer.pin_batch(batch)`: each distinct storage pinned once, views rebuilt.
fn pin_batch<'py>(py: Python<'py>, batch: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("spectramr_io.transfer")?
        .call_method1("pin_batch", (batch,))
}

/// The `(key, shape, dtype, itemsize)` entries of `f.layout(samples)`.
type Entry<'py> = (String, Vec<usize>, Bound<'py, PyAny>, usize);

fn layout<'py>(
    f: &Bound<'py, PyAny>,
    samples: &Bound<'py, PyList>,
    dtype_class: &Bound<'py, PyAny>,
) -> PyResult<Vec<Entry<'py>>> {
    let got = f.call_method1("layout", (samples,))?;
    let what = "collate_fn.layout(samples) must return a dict of key -> (shape, torch.dtype)";
    let Ok(dict) = got.cast::<PyDict>() else {
        return Err(PyTypeError::new_err(format!(
            "{what}, not {}",
            got.get_type().name()?
        )));
    };
    let mut out = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        let entry: PyResult<(Vec<usize>, Bound<'py, PyAny>)> = v.extract();
        let Some((shape, dtype)) = entry
            .ok()
            .filter(|(_, d)| d.is_instance(dtype_class).unwrap_or(false))
        else {
            return Err(PyTypeError::new_err(format!("{what}; {key:?} maps to {v}")));
        };
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        out.push((key, shape, dtype, itemsize));
    }
    Ok(out)
}

/// The batch of `samples` by `f` (see the module doc); `applied` records the slab and the mode.
pub fn collate_fn<'py>(
    f: &Bound<'py, PyAny>,
    samples: Vec<Bound<'py, PyAny>>,
    s: &Slots,
    applied: &Applied,
) -> PyResult<Bound<'py, PyAny>> {
    let py = f.py();
    let samples = PyList::new(py, samples)?;
    let Some((dtype_class, tensor)) = &s.classes else {
        let b = f.call1((samples,))?;
        if !s.pin {
            return Ok(b);
        }
        applied.set(Mode::PinBatch);
        return pin_batch(py, b);
    };
    let (dtype_class, tensor) = (dtype_class.bind(py), tensor.bind(py));
    let entries = layout(f, &samples, dtype_class)?;
    let mut cap = 0usize;
    for (_, shape, _, itemsize) in &entries {
        cap = (cap.checked_add(slab_bytes(shape, *itemsize)?))
            .ok_or_else(|| PyValueError::new_err("out_slots: the layout's slab size overflows"))?;
    }
    applied.grow(cap);
    let dest = Dest::slab_in(py, cap, s.pin)?;
    let views = PyDict::new(py);
    let mut slots = Vec::with_capacity(entries.len());
    for (key, shape, dtype, itemsize) in entries {
        let (t, ptr, nbytes) = dest.alloc(py, &dtype, itemsize, &shape)?;
        views.set_item(&key, t)?;
        slots.push(Slot {
            key,
            ptr,
            nbytes,
            itemsize,
            shape,
            dtype,
        });
    }
    check_spans(&slots, dest.range(), SLAB_ALIGN).map_err(PyValueError::new_err)?;
    let kw = PyDict::new(py);
    kw.set_item("out", &views)?;
    let batch = f.call((samples,), Some(&kw))?;
    written_in_place(&batch, &slots, tensor)?;
    applied.set(Mode::OutSlots);
    if s.pin && has_foreign_tensor(&batch, &slots, tensor)? {
        pin_batch(py, batch)
    } else {
        Ok(batch)
    }
}
