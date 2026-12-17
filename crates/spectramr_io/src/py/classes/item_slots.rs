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
//! outside the layout are pinned as without `out_slots`; `pin_batch` leaves the slab's views alone,
//! so a key that views a slot stays an alias of it.
//!
//! Lifetime: each batch has its own slab, allocated when it is collated, and nothing here keeps
//! or reuses one. Its memory goes back to torch's allocator only when the batch's last tensor is
//! freed (pinned: and once the H2D copies recorded on it have completed), so no slot is written
//! while a batch that holds it, or any view of it, is alive.
//! Equivalence: the collate writes the same bytes; only their addresses change.

use super::super::super::core::shape::numel;
use super::super::plane::err;
use super::slab::{Dest, SLAB_ALIGN, round_up};
use super::tensor::torch;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::atomic::{AtomicUsize, Ordering};

/// How a pass calls its `collate_fn`.
pub struct Slots {
    pub pin: bool,
    pub out_slots: bool,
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

/// One carved view: its key, address, byte length and itemsize.
struct Span {
    key: String,
    ptr: usize,
    nbytes: usize,
    itemsize: usize,
}

/// Refuse views outside the slab `[lo, hi)`, not `align`-aligned from `lo` or not
/// itemsize-aligned, or overlapping another. Empty views hold no bytes and are not checked.
fn check_spans(spans: &[Span], slab: Option<(usize, usize)>, align: usize) -> Result<(), String> {
    let mut held: Vec<&Span> = spans.iter().filter(|s| s.nbytes > 0).collect();
    for s in &held {
        let (key, ptr) = (&s.key, s.ptr);
        match slab {
            Some((lo, hi)) if ptr >= lo && ptr + s.nbytes <= hi => {
                if (ptr - lo) % align != 0 {
                    let off = ptr - lo;
                    return Err(format!(
                        "out slot {key:?} at slab offset {off} is not {align}-byte aligned"
                    ));
                }
                if ptr % s.itemsize != 0 {
                    let n = s.itemsize;
                    return Err(format!(
                        "out slot {key:?} is not aligned to its itemsize {n}"
                    ));
                }
            }
            _ => return Err(format!("out slot {key:?} lies outside the batch's slab")),
        }
    }
    held.sort_by_key(|s| s.ptr);
    for w in held.windows(2) {
        if w[0].ptr + w[0].nbytes > w[1].ptr {
            return Err(format!(
                "out slots {:?} and {:?} overlap",
                w[0].key, w[1].key
            ));
        }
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

fn layout<'py>(f: &Bound<'py, PyAny>, samples: &Bound<'py, PyList>) -> PyResult<Vec<Entry<'py>>> {
    let py = f.py();
    let got = f.call_method1("layout", (samples,))?;
    let what = "collate_fn.layout(samples) must return a dict of key -> (shape, torch.dtype)";
    let Ok(dict) = got.cast::<PyDict>() else {
        return Err(PyTypeError::new_err(format!(
            "{what}, not {}",
            got.get_type().name()?
        )));
    };
    let dtype_class = torch(py)?.getattr("dtype")?;
    let mut out = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        let entry: PyResult<(Vec<usize>, Bound<'py, PyAny>)> = v.extract();
        let Some((shape, dtype)) = entry
            .ok()
            .filter(|(_, d)| d.is_instance(&dtype_class).unwrap_or(false))
        else {
            return Err(PyTypeError::new_err(format!("{what}; {key:?} maps to {v}")));
        };
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        out.push((key, shape, dtype, itemsize));
    }
    Ok(out)
}

/// A tensor's `(address, shape, strides, dtype)`.
type Attrs = (usize, Vec<usize>, Vec<usize>, String);

fn attrs(x: &Bound<'_, PyAny>) -> PyResult<Attrs> {
    Ok((
        x.call_method0("data_ptr")?.extract()?,
        x.getattr("shape")?.extract()?,
        x.call_method0("stride")?.extract()?,
        x.getattr("dtype")?.str()?.to_string(),
    ))
}

/// Refuse a batch whose layout keys are not the carved views (see the module doc). `snaps` was
/// taken before the call: a collate that resizes a view in place changes the live view too.
fn written_in_place(batch: &Bound<'_, PyAny>, snaps: &[(String, Attrs)]) -> PyResult<()> {
    let py = batch.py();
    let tensor = torch(py)?.getattr("Tensor")?;
    for (k, want) in snaps {
        let got = match batch.get_item(k) {
            Ok(t) => Some(t),
            Err(e) if e.is_instance_of::<PyKeyError>(py) => None,
            Err(e) => return Err(e),
        };
        let same = match &got {
            Some(t) if t.is_instance(&tensor)? => &attrs(t)? == want,
            _ => false,
        };
        if !same {
            return Err(PyRuntimeError::new_err(format!(
                "out_slots: the collate_fn's batch[{k:?}] is not the out slot it was given (it \
                 ignored out=, copied it, or resized it); a copy here is the second host write \
                 out_slots removes. Write into out[key] and return it"
            )));
        }
    }
    Ok(())
}

/// The batch of `samples` by `f` (see the module doc); `slab_bytes` records the largest slab.
pub fn collate_fn<'py>(
    f: &Bound<'py, PyAny>,
    samples: Vec<Bound<'py, PyAny>>,
    s: &Slots,
    slab_bytes: &AtomicUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let py = f.py();
    let samples = PyList::new(py, samples)?;
    if !s.out_slots {
        let b = f.call1((samples,))?;
        return if s.pin { pin_batch(py, b) } else { Ok(b) };
    }
    let entries = layout(f, &samples)?;
    let mut cap = 0;
    for (_, shape, _, itemsize) in &entries {
        let n = round_up(numel(shape, *itemsize).map_err(err)? * itemsize);
        cap = usize::checked_add(cap, n)
            .ok_or_else(|| PyValueError::new_err("out_slots: the layout's slab size overflows"))?;
    }
    let dest = Dest::slab_in(py, cap, s.pin)?;
    let views = PyDict::new(py);
    let mut spans = Vec::with_capacity(entries.len());
    let mut snaps = Vec::with_capacity(entries.len());
    for (key, shape, dtype, itemsize) in entries {
        let (t, ptr, nbytes) = dest.alloc(py, &dtype, &shape)?;
        snaps.push((key.clone(), attrs(&t)?));
        views.set_item(&key, t)?;
        spans.push(Span {
            key,
            ptr,
            nbytes,
            itemsize,
        });
    }
    check_spans(&spans, dest.range(), SLAB_ALIGN).map_err(PyValueError::new_err)?;
    slab_bytes.fetch_max(dest.need(), Ordering::Relaxed);
    let kw = PyDict::new(py);
    kw.set_item("out", &views)?;
    let batch = f.call((samples,), Some(&kw))?;
    written_in_place(&batch, &snaps)?;
    if s.pin {
        pin_batch(py, batch)
    } else {
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(key: &str, ptr: usize, nbytes: usize, itemsize: usize) -> Span {
        let key = key.into();
        Span {
            key,
            ptr,
            nbytes,
            itemsize,
        }
    }

    const SLAB: Option<(usize, usize)> = Some((4096, 4096 + 1024));

    #[test]
    fn packed_aligned_views_pass() {
        let s = [span("a", 4096, 300, 4), span("b", 4096 + 512, 512, 8)];
        assert_eq!(check_spans(&s, SLAB, 256), Ok(()));
    }

    #[test]
    fn a_view_off_the_alignment_raises() {
        let s = [span("a", 4096 + 64, 64, 4)];
        let e = check_spans(&s, SLAB, 256).unwrap_err();
        assert!(
            e.contains("\"a\"") && e.contains("not 256-byte aligned"),
            "{e}"
        );
        // Aligned to the slab boundary but not to its own itemsize (a base off the dtype grid).
        let e = check_spans(&[span("c", 4097, 16, 8)], Some((4097, 5000)), 1).unwrap_err();
        assert!(e.contains("\"c\" is not aligned to its itemsize 8"), "{e}");
    }

    #[test]
    fn overlapping_views_raise() {
        let s = [span("b", 4096 + 256, 256, 4), span("a", 4096, 257, 4)];
        let e = check_spans(&s, SLAB, 256).unwrap_err();
        assert!(e.contains("\"a\" and \"b\" overlap"), "{e}");
    }

    #[test]
    fn a_view_outside_the_slab_raises() {
        for (ptr, n) in [(4096 + 768, 512), (1024, 16)] {
            let e = check_spans(&[span("x", ptr, n, 4)], SLAB, 256).unwrap_err();
            assert!(e.contains("outside the batch's slab"), "{e}");
        }
        let e = check_spans(&[span("x", 4096, 4, 4)], None, 256).unwrap_err();
        assert!(e.contains("outside"), "{e}");
    }

    #[test]
    fn empty_views_hold_no_bytes_and_are_not_checked() {
        assert_eq!(check_spans(&[span("e", 0, 0, 4)], None, 256), Ok(()));
    }
}
