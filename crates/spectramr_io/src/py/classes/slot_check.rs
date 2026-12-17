//! The checks on `out_slots`' carved views (`item_slots`): that they are placed inside the slab,
//! aligned and disjoint, that the batch a `collate_fn` returns holds exactly them, and whether
//! anything else in the batch still needs pinning.

use super::super::super::core::shape::c_strides;
use pyo3::exceptions::{PyKeyError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

/// One carved view: what `out` hands the collate and the batch must hand back. Its strides are
/// the contiguous ones of `shape`.
pub(super) struct Slot<D> {
    pub(super) key: String,
    pub(super) ptr: usize,
    pub(super) nbytes: usize,
    pub(super) itemsize: usize,
    pub(super) shape: Vec<usize>,
    pub(super) dtype: D,
}

/// Refuse views outside the slab `[lo, hi)`, not `align`-aligned from `lo` or not
/// itemsize-aligned, or overlapping another. Empty views hold no bytes and are not checked.
pub(super) fn check_spans<D>(
    slots: &[Slot<D>],
    slab: Option<(usize, usize)>,
    align: usize,
) -> Result<(), String> {
    let mut held: Vec<&Slot<D>> = slots.iter().filter(|s| s.nbytes > 0).collect();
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

/// Whether `v` is, or may hold, a tensor: an unknown object counts as holding one.
pub(super) fn may_hold_tensor(v: &Bound<'_, PyAny>, tensor: &Bound<'_, PyAny>) -> PyResult<bool> {
    if v.is_instance(tensor)? {
        return Ok(true);
    }
    if v.is_none()
        || v.is_instance_of::<PyString>()
        || v.is_instance_of::<PyBytes>()
        || v.is_instance_of::<PyBool>()
        || v.is_instance_of::<PyInt>()
        || v.is_instance_of::<PyFloat>()
    {
        return Ok(false);
    }
    if let Ok(d) = v.cast::<PyDict>() {
        for x in d.values() {
            if may_hold_tensor(&x, tensor)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
        for x in v.try_iter()? {
            if may_hold_tensor(&x?, tensor)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    Ok(true)
}

/// Whether `batch` holds a tensor outside the layout's keys (the slots are pinned already).
pub(super) fn has_foreign_tensor<D>(
    batch: &Bound<'_, PyAny>,
    slots: &[Slot<D>],
    tensor: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let Ok(d) = batch.cast::<PyDict>() else {
        return Ok(true);
    };
    for (k, v) in d.iter() {
        let ours = k
            .extract::<String>()
            .is_ok_and(|k| slots.iter().any(|s| s.key == k));
        if !ours && may_hold_tensor(&v, tensor)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `t` is `slot`'s view: address, shape, contiguous strides and dtype. A collate that
/// resized the view in place changed the live view, so the slot (taken at alloc) still differs.
pub(super) fn is_slot(t: &Bound<'_, PyAny>, slot: &Slot<Bound<'_, PyAny>>) -> PyResult<bool> {
    let shape: Vec<usize> = t.getattr("shape")?.extract()?;
    if shape != slot.shape || !t.getattr("dtype")?.is(&slot.dtype) {
        return Ok(false);
    }
    if slot.nbytes == 0 {
        return Ok(true);
    }
    let ptr: usize = t.call_method0("data_ptr")?.extract()?;
    let strides: Vec<usize> = t.call_method0("stride")?.extract()?;
    Ok(ptr == slot.ptr && strides == c_strides(&slot.shape))
}

/// Refuse a batch whose layout keys are not the carved views (see the module doc).
pub(super) fn written_in_place(
    batch: &Bound<'_, PyAny>,
    slots: &[Slot<Bound<'_, PyAny>>],
    tensor: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let py = batch.py();
    for slot in slots {
        let got = match batch.get_item(&slot.key) {
            Ok(t) => Some(t),
            Err(e) if e.is_instance_of::<PyKeyError>(py) => None,
            Err(e) => return Err(e),
        };
        let same = match &got {
            Some(t) if t.is_instance(tensor)? => is_slot(t, slot)?,
            _ => false,
        };
        if !same {
            let k = &slot.key;
            return Err(PyRuntimeError::new_err(format!(
                "out_slots: the collate_fn's batch[{k:?}] is not the out slot it was given (it \
                 ignored out=, copied it, or resized it); a copy here is the second host write \
                 out_slots removes. Write into out[key] and return it"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(key: &str, ptr: usize, nbytes: usize, itemsize: usize) -> Slot<()> {
        let key = key.into();
        Slot {
            key,
            ptr,
            nbytes,
            itemsize,
            shape: Vec::new(),
            dtype: (),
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
