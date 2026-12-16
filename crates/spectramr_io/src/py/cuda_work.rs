//! cuFFT work areas allocated through torch for callers that pass none: a `torch.empty` uint8
//! tensor on the caller's device, made once per (device, stream, plan) and held for the process,
//! so the work area still comes from torch's caching allocator and nothing allocates per call.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// `(device, stream, plan dims, batch)`.
pub type WorkKey = (i32, u64, [usize; 3], usize);

type Cache = Mutex<HashMap<WorkKey, (Py<PyAny>, u64, usize)>>;

fn cache() -> &'static Cache {
    static C: OnceLock<Cache> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The `(pointer, bytes)` of `key`'s held work area of at least `bytes`, allocated on first use
/// on the device's current stream (the caller's).
pub fn torch_work(py: Python<'_>, key: WorkKey, bytes: usize) -> PyResult<(u64, usize)> {
    let mut map = cache()
        .lock()
        .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("work-area cache poisoned"))?;
    if let Some((_, ptr, n)) = map.get(&key)
        && *n >= bytes
    {
        return Ok((*ptr, *n));
    }
    let torch = py.import("torch")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", torch.getattr("uint8")?)?;
    kw.set_item("device", format!("cuda:{}", key.0))?;
    let t = torch.call_method("empty", ((bytes.max(1),),), Some(&kw))?;
    let ptr: u64 = t.call_method0("data_ptr")?.extract()?;
    map.insert(key, (t.unbind(), ptr, bytes));
    Ok((ptr, bytes))
}
