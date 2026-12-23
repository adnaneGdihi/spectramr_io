//! `EspiritCacheCore`: the one map cache of a plane `ESPIRiTSensitivityTransform`, built by its
//! shell's constructor (stages are rebuilt per call), with the owner's `loader_chain` and
//! `cache_max_mb` checks and messages (`espirit_sensitivity.py:118-136`). `cache_dir`
//! (off by default, allowed on both chains) adds the disk layer of `espirit_disk`. It pickles by
//! those knobs and restarts empty and with zero counts, as the owner's `__getstate__` drops
//! `_cache`; the files stay.

use super::super::super::transforms::project::espirit_disk::Disk;
use super::super::super::transforms::project::espirit_stage::MapCache;
use super::super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

#[pyclass(name = "EspiritCacheCore", module = "spectramr_io", frozen)]
pub struct EspiritCacheCore {
    pub cache: Option<Arc<MapCache>>,
    #[pyo3(get)]
    cache_max_mb: f64,
    #[pyo3(get)]
    loader_chain: Option<String>,
}

impl EspiritCacheCore {
    fn disk(&self) -> Option<&Disk> {
        self.cache.as_ref()?.disk.as_ref()
    }
}

#[pymethods]
impl EspiritCacheCore {
    #[new]
    #[pyo3(signature = (cache_max_mb=None, loader_chain=None, cache_dir=None))]
    fn new(
        cache_max_mb: Option<&Bound<'_, PyAny>>,
        loader_chain: Option<&Bound<'_, PyAny>>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let chain: Option<String> = match loader_chain {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => match v
                .extract::<String>()
                .ok()
                .filter(|s| s == "TRAIN" || s == "VAL")
            {
                Some(s) => Some(s),
                None => {
                    return Err(PyValueError::new_err(format!(
                        "espirit_sensitivity loader_chain must be 'TRAIN' or 'VAL', got {}.",
                        v.repr()?
                    )));
                }
            },
        };
        let mb = cache_max_mb.filter(|v| !v.is_none());
        if let Some(v) = mb {
            if v.lt(0)? {
                return Err(PyValueError::new_err(format!(
                    "espirit_sensitivity cache_max_mb must be >= 0, got {}.",
                    v.str()?
                )));
            }
            if chain.as_deref() == Some("TRAIN") && v.is_truthy()? {
                return Err(PyValueError::new_err(format!(
                    "espirit_sensitivity cache_max_mb={} cannot hit on the train chain: the train \
                     queue re-forks its subject workers every epoch, so the cache would only hold \
                     memory. Remove cache_max_mb, or set it to 0.",
                    v.str()?
                )));
            }
        }
        let mb: f64 = match mb {
            Some(v) => v.extract()?,
            None if chain.as_deref() == Some("TRAIN") => 0.0,
            None => 256.0,
        };
        // `int(cache_max_mb * 2**20)`; a zero budget keys nothing, as the owner's `<= 0`.
        let budget = (mb * 1_048_576.0) as usize;
        let disk = (cache_dir.as_deref().map(Disk::new).transpose()).map_err(err)?;
        let cache = (mb > 0.0 || disk.is_some()).then(|| Arc::new(MapCache::new(budget, disk)));
        Ok(Self {
            cache,
            cache_max_mb: mb,
            loader_chain: chain,
        })
    }

    fn __getnewargs__(&self) -> (f64, Option<String>, Option<OsString>) {
        (
            self.cache_max_mb,
            self.loader_chain.clone(),
            self.cache_dir(),
        )
    }

    /// The disk layer's directory as a str, or None.
    #[getter]
    fn cache_dir(&self) -> Option<OsString> {
        self.disk().map(|d| d.dir().as_os_str().to_owned())
    }

    /// The disk layer's counts in this process, None without a `cache_dir`. A lookup answered from
    /// memory reaches no counter. `write_error` is the failure that stopped the writes, if any.
    fn disk_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(disk) = self.disk() else {
            return Ok(None);
        };
        let (d, n) = (PyDict::new(py), &disk.counts);
        for (name, count) in [
            ("hits", &n.hits),
            ("misses", &n.misses),
            ("rejected", &n.rejected),
            ("writes", &n.writes),
            ("write_failed", &n.write_failed),
            ("bytes", &n.bytes),
        ] {
            d.set_item(name, count.load(Relaxed))?;
        }
        d.set_item("write_error", disk.write_error.get())?;
        Ok(Some(d))
    }

    /// `cached_scans`: the maps held.
    fn cached_scans(&self) -> PyResult<usize> {
        self.cache
            .as_ref()
            .map_or(Ok(0), |c| c.held_count().map_err(err))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EspiritCacheCore>()
}
