//! Where a collated batch's buffers are allocated: pageable, pinned one buffer per distinct
//! storage, or carved out of one pinned slab per batch.
//!
//! A slab is one `torch.empty(cap, uint8, pin_memory=True)` from torch's caching host allocator;
//! each buffer the collate writes is a 256-byte-aligned view of it (the slab viewed as the dtype,
//! once per dtype, then `narrow` and the shape), and the small tensors the collate builds from numbers are copied in. Every
//! tensor of the batch then shares one storage, so `transfer.to_device` issues one copy per batch.
//! A buffer that does not fit is allocated pinned on its own, and the slab records how much the
//! batch needed (`need`), which sizes the next batch's slab: a pass's first batch, and a batch
//! larger than any before, are served per buffer.
//!
//! The ring of recycled slabs is torch's caching host allocator: a freed slab's block is reused
//! only after the events of the copies that read it have completed (it records one on each
//! non-blocking H2D), and only once no view of it is alive, so a consumer that keeps a batch can
//! never see it overwritten. Equivalence: the collate writes the same bytes; only their addresses
//! change. A key's `untyped_storage()` is the whole slab (clone a tensor before `torch.save`).

use super::super::super::core::shape::numel;
use super::super::plane::err;
use super::tensor::{torch, view};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::cell::{Cell, RefCell};

/// Slab views start on this boundary: every itemsize divides it, and it is the DMA engine's
/// preferred source alignment.
pub const SLAB_ALIGN: usize = 256;

/// `n` rounded up to the slab alignment: the bytes a buffer of `n` takes in a slab.
pub fn round_up(n: usize) -> usize {
    n.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

/// The bytes of a `shape` buffer of `itemsize`-byte elements (checked, within `isize::MAX`).
fn nbytes_of(shape: &[usize], itemsize: usize) -> PyResult<usize> {
    Ok(numel(shape, itemsize).map_err(err)? * itemsize)
}

fn padded(nbytes: usize) -> PyResult<usize> {
    nbytes
        .checked_next_multiple_of(SLAB_ALIGN)
        .ok_or_else(|| PyValueError::new_err("a slab buffer's padded size overflows"))
}

/// The bytes a `shape` buffer takes in a slab: its size rounded up to the slab alignment.
pub fn slab_bytes(shape: &[usize], itemsize: usize) -> PyResult<usize> {
    padded(nbytes_of(shape, itemsize)?)
}

struct Slab<'py> {
    buf: Bound<'py, PyAny>,
    base: usize,
    cap: usize,
    used: usize,
    /// `buf` viewed as each dtype asked for so far.
    typed: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
}

impl<'py> Slab<'py> {
    fn as_dtype(&mut self, dtype: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if let Some((_, v)) = self.typed.iter().find(|(d, _)| d.is(dtype)) {
            return Ok(v.clone());
        }
        let v = self.buf.call_method1("view", (dtype,))?;
        self.typed.push((dtype.clone(), v.clone()));
        Ok(v)
    }
}

/// The destination of one batch's buffers (see the module doc).
pub struct Dest<'py> {
    pin: bool,
    slab: RefCell<Option<Slab<'py>>>,
    need: Cell<usize>,
}

impl<'py> Dest<'py> {
    /// Pageable (`pin` false) or one pinned buffer per distinct storage.
    pub fn new(pin: bool) -> Self {
        Self {
            pin,
            slab: RefCell::new(None),
            need: Cell::new(0),
        }
    }

    /// Pinned, carved from one slab of `cap` bytes (0: per buffer until a size is known).
    pub fn slab(py: Python<'py>, cap: usize) -> PyResult<Self> {
        Self::slab_in(py, cap, true)
    }

    /// Carved from one slab of `cap` bytes, page-locked with `pin` (pageable without).
    pub fn slab_in(py: Python<'py>, cap: usize, pin: bool) -> PyResult<Self> {
        let d = Self::new(pin);
        if cap > 0 {
            let buf = empty(py, &torch(py)?.getattr("uint8")?, &[cap], pin)?;
            let base = view(&buf)?.ptr;
            *d.slab.borrow_mut() = Some(Slab {
                buf,
                base,
                cap,
                used: 0,
                typed: Vec::new(),
            });
        }
        Ok(d)
    }

    /// The slab's address range `[base, base + cap)`, None without a slab.
    pub fn range(&self) -> Option<(usize, usize)> {
        self.slab
            .borrow()
            .as_ref()
            .map(|s| (s.base, s.base + s.cap))
    }

    /// Whether the destination is page-locked.
    pub fn is_pinned(&self) -> bool {
        self.pin
    }

    /// The bytes this batch asked for, each buffer rounded to the slab alignment.
    pub fn need(&self) -> usize {
        self.need.get()
    }

    /// A new uninitialised tensor of `dtype` (`itemsize` bytes an element) and `shape`, with its
    /// address and byte length.
    pub fn alloc(
        &self,
        py: Python<'py>,
        dtype: &Bound<'py, PyAny>,
        itemsize: usize,
        shape: &[usize],
    ) -> PyResult<(Bound<'py, PyAny>, usize, usize)> {
        let nbytes = nbytes_of(shape, itemsize)?;
        let need = (self.need.get()).checked_add(padded(nbytes)?);
        self.need
            .set(need.ok_or_else(|| PyValueError::new_err("a batch's slab size overflows"))?);
        if nbytes > 0
            && let Some(s) = self.slab.borrow_mut().as_mut()
        {
            let off = round_up(s.used);
            if off + nbytes <= s.cap {
                s.used = off + nbytes;
                let t = s
                    .as_dtype(dtype)?
                    .call_method1("narrow", (0, off / itemsize, nbytes / itemsize))?
                    .call_method1("view", (PyTuple::new(py, shape)?,))?;
                return Ok((t, s.base + off, nbytes));
            }
        }
        let t = empty(py, dtype, shape, self.pin)?;
        let v = view(&t)?;
        Ok((t, v.ptr, v.nbytes))
    }

    /// `t` (a small CPU tensor the collate made, e.g. of numbers) in this destination.
    pub fn adopt(&self, py: Python<'py>, t: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if !self.pin {
            return Ok(t);
        }
        let shape: Vec<usize> = t.getattr("shape")?.extract()?;
        let dtype = t.getattr("dtype")?;
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        let (dst, _, _) = self.alloc(py, &dtype, itemsize, &shape)?;
        dst.call_method1("copy_", (t,))
    }
}

/// `torch.empty(shape, dtype=dtype, pin_memory=pin)`.
pub fn empty<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
    pin: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("dtype", dtype)?;
    kw.set_item("pin_memory", pin)?;
    torch(py)?
        .getattr("empty")?
        .call((PyTuple::new(py, shape)?,), Some(&kw))
}
