//! `EspiritCacheCore`: the one map cache of a plane `ESPIRiTSensitivityTransform`, built by its
//! shell's constructor (stages are rebuilt per call), with the owner's `loader_chain` and
//! `cache_max_mb` checks and messages (`espirit_sensitivity.py:118-136`). It pickles by those two
//! knobs and restarts empty, as the owner's `__getstate__` drops `_cache`.

use super::super::super::transforms::project::espirit_stage::MapCache;
use super::super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(name = "EspiritCacheCore", module = "spectramr_native", frozen)]
pub struct EspiritCacheCore {
    pub cache: Option<Arc<MapCache>>,
    #[pyo3(get)]
    cache_max_mb: f64,
    #[pyo3(get)]
    loader_chain: Option<String>,
}

#[pymethods]
impl EspiritCacheCore {
    #[new]
    #[pyo3(signature = (cache_max_mb=None, loader_chain=None))]
    fn new(
        cache_max_mb: Option<&Bound<'_, PyAny>>,
        loader_chain: Option<&Bound<'_, PyAny>>,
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
        let cache = (mb > 0.0).then(|| Arc::new(MapCache::new(budget)));
        Ok(Self {
            cache,
            cache_max_mb: mb,
            loader_chain: chain,
        })
    }

    fn __getnewargs__(&self) -> (f64, Option<String>) {
        (self.cache_max_mb, self.loader_chain.clone())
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
