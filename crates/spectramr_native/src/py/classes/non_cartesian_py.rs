//! `NonCartesianCore`: the one trajectory, DCF and NUFFT-plan cache of a plane
//! `NonCartesianSimulationTransform`, built by its shell's constructor and shared by every stage
//! built from it (stages are rebuilt per call), as the owner's per-instance `_cached_traj`. The
//! pattern is validated here (the owner's error). It pickles by its knobs (`__getnewargs__`), the
//! cache restarting empty in a loader worker. `MRFSpiralCore` does the same for the MRF spiral.

use super::super::super::transforms::project::mrf_spiral::SpiralWindows;
use super::super::super::transforms::project::non_cartesian::{Acquisitions, Pattern};
use super::super::plane::err;
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(name = "NonCartesianCore", module = "spectramr_native", frozen)]
pub struct NonCartesianCore {
    pub inner: Arc<Acquisitions>,
}

#[pymethods]
impl NonCartesianCore {
    #[new]
    fn new(pattern: &str, acceleration: f64) -> PyResult<Self> {
        let p = Pattern::parse(pattern).map_err(err)?;
        Ok(Self {
            inner: Arc::new(Acquisitions::new(p, acceleration)),
        })
    }

    fn __getnewargs__(&self) -> (&'static str, f64) {
        (self.inner.pattern.name(), self.inner.acceleration)
    }
}

/// `MRFSpiralCore`: the one operator cache of a plane `MRFSpiralTrajectorySimulation` (the
/// owner's per-instance `_plans`), from the owner's window angles; pickles by its knobs.
#[pyclass(name = "MRFSpiralCore", module = "spectramr_native", frozen)]
pub struct MrfSpiralCore {
    pub inner: Arc<SpiralWindows>,
}

#[pymethods]
impl MrfSpiralCore {
    #[new]
    fn new(angles: Vec<f32>, n_interleaves: usize, dcf_iterations: usize) -> Self {
        Self {
            inner: Arc::new(SpiralWindows::new(angles, n_interleaves, dcf_iterations)),
        }
    }

    fn __getnewargs__(&self) -> (Vec<f32>, usize, usize) {
        let w = &self.inner;
        (w.angles.clone(), w.n_interleaves, w.dcf_iterations)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NonCartesianCore>()?;
    m.add_class::<MrfSpiralCore>()
}
