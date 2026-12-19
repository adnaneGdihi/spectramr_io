//! Python binding of `degrade::DegradationChain`: the class `DegradationChainCore(links,
//! requirements)` and the exceptions of the owner's chain. `links` is `[(axis, theta), ...]` or
//! `(axis, theta, options)` per link (`options`: the axis kwargs of that link, a dict), and
//! `requirements` names the inputs the caller will have (`multicoil`, `qmaps`, `fat_map`,
//! `vessel_map`, `trajectory_radial`, `sequence_epi`); a refusal is raised at construction.
//! `apply_into(x, out, seed, inputs, threads)` writes `|y|` into the float32 `out`; the GIL is
//! released around the kernels.

use super::super::degrade::inputs::Input;
use super::super::degrade::{
    Available, ChainError, ChainLink, Data, DegradationChain, REQUIRES, Requirement,
};
use super::degrade::opts_of;
use super::degrade_inputs::inputs_of;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

pyo3::create_exception!(
    spectramr_io,
    UnapplicableAxisError,
    PyValueError,
    "An axis that cannot be applied as a standalone registry operator."
);
pyo3::create_exception!(
    spectramr_io,
    UnreplayableAxisError,
    PyValueError,
    "An axis the fit can score but the simulator would not reproduce."
);
pyo3::create_exception!(
    spectramr_io,
    MissingInput,
    PyValueError,
    "A degradation's declared requirement was not supplied; `.name` and `.requirement`."
);

/// `(axis, theta)` or `(axis, theta, options)` per link, as the Python chain passes them.
pub(super) fn links_of(items: &[Bound<'_, PyAny>]) -> PyResult<Vec<ChainLink>> {
    items
        .iter()
        .map(|it| {
            let t = it.cast::<PyTuple>().map_err(|_| {
                PyTypeError::new_err("a link is (axis, theta) or (axis, theta, options)")
            })?;
            let n = t.len();
            if !(2..=3).contains(&n) {
                return Err(PyValueError::new_err(format!(
                    "a link is (axis, theta) or (axis, theta, options), got {n} items"
                )));
            }
            let axis: String = t.get_item(0)?.extract()?;
            let theta: f64 = t.get_item(1)?.extract()?;
            let link = ChainLink::new(axis, theta);
            if n == 2 {
                return Ok(link);
            }
            let o = t.get_item(2)?;
            let dict = if o.is_none() {
                None
            } else {
                Some(o.cast::<PyDict>().map_err(|_| {
                    PyTypeError::new_err("a link's options must be a dict of axis kwargs")
                })?)
            };
            Ok(link.with_options(opts_of(dict)?))
        })
        .collect()
}

fn chain_err(py: Python<'_>, e: ChainError) -> PyErr {
    match e {
        ChainError::Unapplicable(m) => UnapplicableAxisError::new_err(m),
        ChainError::Unreplayable(m) => UnreplayableAxisError::new_err(m),
        ChainError::Missing { axis, requirement } => {
            let msg = ChainError::Missing {
                axis: axis.clone(),
                requirement,
            }
            .to_string();
            let out = MissingInput::new_err(msg);
            let v = out.value(py);
            let _ = v.setattr("name", axis);
            let _ = v.setattr("requirement", requirement.name());
            out
        }
        ChainError::Other(e) => err(e),
    }
}

#[pyclass(frozen, module = "spectramr_io")]
struct DegradationChainCore {
    inner: DegradationChain,
}

#[pymethods]
impl DegradationChainCore {
    #[new]
    #[pyo3(signature = (links, requirements=None))]
    fn new(
        py: Python<'_>,
        links: Vec<Bound<'_, PyAny>>,
        requirements: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut have = Vec::new();
        for n in requirements.unwrap_or_default() {
            let r = Requirement::NAMES
                .iter()
                .find(|(k, _)| *k == n)
                .ok_or_else(|| {
                    let valid: Vec<&str> = Requirement::NAMES.iter().map(|(k, _)| *k).collect();
                    PyValueError::new_err(format!("unknown requirement {n:?}; valid: {valid:?}"))
                })?;
            have.push(r.1);
        }
        let links = links_of(&links)?;
        DegradationChain::new(links, Available(have))
            .map(|inner| Self { inner })
            .map_err(|e| chain_err(py, e))
    }

    #[getter]
    fn axes(&self) -> Vec<String> {
        self.inner.axes().into_iter().map(str::to_owned).collect()
    }

    #[getter]
    fn thetas(&self) -> Vec<f64> {
        self.inner.thetas()
    }

    fn with_thetas(&self, py: Python<'_>, thetas: Vec<f64>) -> PyResult<Self> {
        self.inner
            .with_thetas(&thetas)
            .map(|inner| Self { inner })
            .map_err(|e| chain_err(py, e))
    }

    fn to_digital_twin_config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let cfg = self.inner.to_digital_twin_config();
        let (d, ranges) = (PyDict::new(py), PyDict::new(py));
        d.set_item("enabled", cfg.enabled)?;
        d.set_item("progressive_degradations", cfg.progressive_degradations)?;
        for (axis, r) in cfg.degradation_ranges {
            ranges.set_item(axis, r)?;
        }
        d.set_item("degradation_ranges", ranges)?;
        Ok(d)
    }

    #[pyo3(signature = (x, out, seed, inputs=None, threads=None))]
    fn apply_into(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
        seed: i128,
        inputs: Option<&Bound<'_, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        no_overlap(py, x, out)?;
        let shape = shape_of(x)?;
        let shape: [usize; 4] = shape.as_slice().try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "x must be 4-D (slices, C, PE, RO), got shape {shape:?}"
            ))
        })?;
        if shape_of(out)? != shape {
            return Err(PyValueError::new_err("out must have the shape of x"));
        }
        if dtype_name("out", out)? != "float32" {
            return Err(PyTypeError::new_err("out must be float32 (the magnitude)"));
        }
        let given: Vec<Input> = inputs_of(inputs)?.as_slice().to_vec();
        let threads = threads_of(threads)?;
        let mut ow: PyReadwriteArrayDyn<'_, f32> = out.extract()?;
        let d = super::c_slice_mut("out", &mut ow)?;
        let mut run = |data: Data| self.inner.apply(shape, data, seed, &given, threads, d);
        match dtype_name("x", x)?.as_str() {
            "complex64" => {
                let xr: PyReadonlyArrayDyn<'_, Complex<f32>> = x.extract()?;
                let s = super::c_slice("x", &xr)?;
                py.detach(|| run(Data::Complex(s)))
            }
            "float32" => {
                let xr: PyReadonlyArrayDyn<'_, f32> = x.extract()?;
                let s = super::c_slice("x", &xr)?;
                py.detach(|| run(Data::Real(s)))
            }
            other => {
                return Err(PyTypeError::new_err(format!(
                    "a chain takes complex64 or float32, got {other}"
                )));
            }
        }
        .map_err(err)
    }
}

/// `[(axis, requirement)]` the chain checks at construction, for a test against the live registry.
#[pyfunction]
fn degrade_chain_requirements() -> Vec<(&'static str, &'static str)> {
    REQUIRES.iter().map(|(a, r)| (*a, r.name())).collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<DegradationChainCore>()?;
    m.add(
        "UnapplicableAxisError",
        py.get_type::<UnapplicableAxisError>(),
    )?;
    m.add(
        "UnreplayableAxisError",
        py.get_type::<UnreplayableAxisError>(),
    )?;
    m.add("MissingInput", py.get_type::<MissingInput>())?;
    m.add_function(wrap_pyfunction!(degrade_chain_requirements, m)?)
}
