//! CPU placement of a loader pass's worker threads (`plane_item_pass(..., cpus=[...])`).
//!
//! Each worker thread binds itself to `cpus` (`os::CpuSet`, Linux only) before its first job, so the
//! samples it decodes and the pinned slab it allocates and fills land on that NUMA node: Linux
//! places a page on the node of the thread that first touches it, and `cudaHostAlloc` touches
//! the pages it locks. Picking the cores of the node the GPU hangs off
//! (`spectramr_io.numa.gpu_local_cpus`) keeps both the fill and the DMA read node-local.
//!
//! Validation: `cpus` is non-empty, every CPU exists and is in the process's allowed set (the
//! job's cgroup), and the pass has worker threads (the consumer's own thread is never rebound);
//! anything else raises before a thread starts. The pass reports the set back as `.cpus`.

use super::super::super::core::os;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use std::cell::Cell;

/// A validated CPU set, copied into every worker.
#[derive(Clone, Copy)]
pub struct CpuSet(os::CpuSet);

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
        let ok = os::CpuSet::allowed().map_err(|e| PyOSError::new_err(e.to_string()))?;
        let mut set = os::CpuSet::empty();
        let mut refused = Vec::new();
        for &c in cpus {
            if ok.contains(c) {
                set.insert(c);
            } else {
                refused.push(c);
            }
        }
        if !refused.is_empty() {
            let have: Vec<usize> = (0..os::CpuSet::MAX).filter(|&c| ok.contains(c)).collect();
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
        self.0
            .bind_current_thread()
            .map_err(|e| PyOSError::new_err(e.to_string()))?;
        BOUND.set(true);
        Ok(())
    }
}
