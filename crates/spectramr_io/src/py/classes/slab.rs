//! Where a collated batch's buffers are allocated: pageable, pinned one buffer per distinct
//! storage, or carved out of one pinned slab per batch.
//!
//! A slab is one `torch.empty(cap, uint8, pin_memory=True)` from torch's caching host allocator;
//! each buffer the collate writes is a 256-byte-aligned view of it (`narrow`, then `view(dtype)`
//! and the shape), and the small tensors the collate builds from numbers are copied in. Every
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

struct Slab<'py> {
    buf: Bound<'py, PyAny>,
    base: usize,
    cap: usize,
    used: usize,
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

    /// The bytes this batch asked for of a slab, each buffer rounded to the slab alignment; 0 for a
    /// pageable destination without one.
    pub fn need(&self) -> usize {
        self.need.get()
    }

    /// A new uninitialised tensor of `dtype` and `shape`, with its address and byte length.
    pub fn alloc(
        &self,
        py: Python<'py>,
        dtype: &Bound<'py, PyAny>,
        shape: &[usize],
    ) -> PyResult<(Bound<'py, PyAny>, usize, usize)> {
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        let nbytes = numel(shape, itemsize).map_err(err)? * itemsize;
        if self.pin || self.slab.borrow().is_some() {
            self.need.set(self.need.get() + round_up(nbytes));
        }
        if nbytes > 0
            && let Some(s) = self.slab.borrow_mut().as_mut()
        {
            let off = round_up(s.used);
            if off + nbytes <= s.cap {
                s.used = off + nbytes;
                let t = s
                    .buf
                    .call_method1("narrow", (0, off, nbytes))?
                    .call_method1("view", (dtype,))?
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
        let (dst, _, _) = self.alloc(py, &t.getattr("dtype")?, &shape)?;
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
