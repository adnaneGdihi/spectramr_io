//! CPU placement of a loader pass's worker threads (`plane_item_pass(..., cpus=[...])`).
//!
//! Each worker thread binds itself to `cpus` (`sched_setaffinity`) before its first job, so the
//! samples it decodes and the pinned slab it allocates and fills land on that NUMA node: Linux
//! places a page on the node of the thread that first touches it, and `cudaHostAlloc` touches
//! the pages it locks. Picking the cores of the node the GPU hangs off
//! (`spectramr_io.numa.gpu_local_cpus`) keeps both the fill and the DMA read node-local.
//!
//! Validation: `cpus` is non-empty, every CPU exists and is in the process's allowed set (the
//! job's cgroup), and the pass has worker threads (the consumer's own thread is never rebound);
//! anything else raises before a thread starts. The pass reports the set back as `.cpus`.

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use std::cell::Cell;

/// A validated CPU set, copied into every worker.
#[derive(Clone, Copy)]
pub struct CpuSet(libc::cpu_set_t);

// SAFETY: `cpu_set_t` is a plain bit array; it holds no pointers.
unsafe impl Send for CpuSet {}
unsafe impl Sync for CpuSet {}

fn allowed() -> PyResult<libc::cpu_set_t> {
    // SAFETY: `cpu_set_t` is plain data, all-zero is the empty set; the size is its own.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set) };
    if rc != 0 {
        return Err(PyOSError::new_err(format!(
            "sched_getaffinity: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(set)
}

impl CpuSet {
    /// `cpus` checked against the process's allowed set (see the module doc).
    pub fn of(cpus: &[usize], workers: usize) -> PyResult<Self> {
        if workers == 0 {
            return Err(PyValueError::new_err(
                "cpus=... binds the pass's worker threads; with num_workers=0 there are none \
                 (the calling thread is never rebound)",
            ));
        }
        if cpus.is_empty() {
            return Err(PyValueError::new_err("cpus must name at least one CPU"));
        }
        let ok = allowed()?;
        let max = 8 * std::mem::size_of::<libc::cpu_set_t>();
        // SAFETY: as in `allowed`.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let mut refused = Vec::new();
        for &c in cpus {
            // SAFETY: `c < max` is checked first, so CPU_ISSET/CPU_SET stay inside the set.
            if c >= max || !unsafe { libc::CPU_ISSET(c, &ok) } {
                refused.push(c);
            } else {
                unsafe { libc::CPU_SET(c, &mut set) };
            }
        }
        if !refused.is_empty() {
            let have: Vec<usize> = (0..max)
                .filter(|&c| unsafe { libc::CPU_ISSET(c, &ok) })
                .collect();
            return Err(PyValueError::new_err(format!(
                "cpus {refused:?} are not in this process's allowed CPUs {have:?}"
            )));
        }
        Ok(Self(set))
    }

    /// Bind the calling worker thread to the set, once per thread.
    pub fn enter(&self) -> PyResult<()> {
        thread_local!(static BOUND: Cell<bool> = const { Cell::new(false) });
        if BOUND.get() {
            return Ok(());
        }
        // SAFETY: `self.0` is a valid set of its own size; pid 0 is the calling thread.
        let rc = unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&self.0), &self.0) };
        if rc != 0 {
            return Err(PyOSError::new_err(format!(
                "sched_setaffinity: {}",
                std::io::Error::last_os_error()
            )));
        }
        BOUND.set(true);
        Ok(())
    }
}
