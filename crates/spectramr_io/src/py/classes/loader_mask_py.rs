//! `LoaderMaskCore`: the one mask cache of a plane `PhysicsInformedMasking`, built by its shell's
//! constructor and shared by every stage built from it (stages are rebuilt per call), as the
//! owner's per-instance `_mask_cache`. Knobs are validated here: an unknown pattern or line axis
//! raises. It pickles by its knobs (`__getnewargs__`), so a shell crosses into a loader worker.

use super::super::super::masks::loader::Pattern;
use super::super::super::transforms::project::loader_mask::LoaderMask;
use super::super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(name = "LoaderMaskCore", module = "spectramr_io", frozen)]
pub struct LoaderMaskCore {
    pub inner: Arc<LoaderMask>,
}

#[pymethods]
impl LoaderMaskCore {
    #[new]
    fn new(
        acceleration: f64,
        center_fraction: f64,
        line_axis: &str,
        pattern: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let rows = match line_axis {
            "y" => true,
            "x" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "line_axis {other:?}; expected 'y' or 'x'"
                )));
            }
        };
        let pattern = Pattern::parse(pattern).map_err(err)?;
        pattern.check_acceleration(acceleration).map_err(err)?;
        let inner = LoaderMask::new(acceleration, center_fraction, rows, pattern, seed);
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Pickled by its knobs, the cache restarting empty in the worker (masks are fixed per
    /// shape, so a rebuilt one is the same).
    fn __getnewargs__(&self) -> (f64, f64, &'static str, &'static str, u64) {
        let m = &self.inner;
        let axis = if m.rows { "y" } else { "x" };
        (
            m.acceleration,
            m.center_fraction,
            axis,
            m.pattern.name(),
            m.seed,
        )
    }

    /// `realised_acceleration(width, height)`: the mask of `(n1, n2)` built if needed. For
    /// `equispaced` this is the value of an item that acquired every line; a zero-padded one
    /// carries its own under the sample key `realised_acceleration`.
    fn realised(&self, py: Python<'_>, n1: usize, n2: usize) -> PyResult<f64> {
        let inner = self.inner.clone();
        py.detach(move || inner.get(n1, n2))
            .map(|b| b.realised)
            .map_err(err)
    }

    /// `[((n1, n2), shots)]` of the SLE masks built so far, sorted.
    fn shots(&self) -> PyResult<Vec<((usize, usize), usize)>> {
        self.inner.shots().map_err(err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LoaderMaskCore>()
}
