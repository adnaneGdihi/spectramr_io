//! `MultiDomainLoader` and `ChainedDomainLoader`: the Python balancers (`site_balancer`,
//! `domain_labelled_balancer`, `federated_balancer`) over the plane's per-domain loaders. They
//! hold the loaders and the plan; each `iter` is a `MultiDomainPass` (`multi_domain`). Rank
//! sharding is the loaders': each rank builds its own balancer over its own shard and lengths.

use super::multi_domain::MultiDomainPass;
use crate::batch::balance::{Fault, Mode, Plan, Request};
use pyo3::exceptions::{PyAttributeError, PyNotImplementedError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

fn fault(f: Fault) -> PyErr {
    match f {
        Fault::Value(m) => PyValueError::new_err(m),
        Fault::Unsupported(m) => PyNotImplementedError::new_err(m),
        Fault::Overflow(m) => PyOverflowError::new_err(m),
    }
}

/// `(key, value)` of a mapping, in its order; keys must be `str`.
fn items<'py>(map: &Bound<'py, PyAny>) -> PyResult<Vec<(Bound<'py, PyString>, Bound<'py, PyAny>)>> {
    map.call_method0("items")?
        .try_iter()?
        .map(|kv| kv?.extract())
        .collect()
}

/// `build_balancer(loaders, strategy, weights, local_epochs)`: the loader of a multi-domain run.
#[pyclass(name = "MultiDomainLoader", module = "spectramr_io")]
pub struct MultiDomainLoader {
    loaders: Py<PyAny>,
    items: Vec<Py<PyAny>>,
    names: Vec<Py<PyString>>,
    weights: Py<PyAny>,
    strategy: String,
    plan: Plan,
}

impl MultiDomainLoader {
    fn lens(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        self.items.iter().map(|l| l.bind(py).len()).collect()
    }

    fn federated(&self, what: &str) -> PyResult<()> {
        if self.plan.mode == Mode::Federated {
            return Ok(());
        }
        Err(PyAttributeError::new_err(format!(
            "'MultiDomainLoader' with strategy '{}' has no attribute '{what}'",
            self.strategy
        )))
    }
}

#[pymethods]
impl MultiDomainLoader {
    #[new]
    #[pyo3(signature = (loaders, strategy="round_robin", weights=None, local_epochs=None))]
    fn new(
        py: Python<'_>,
        loaders: &Bound<'_, PyAny>,
        strategy: &str,
        weights: Option<&Bound<'_, PyAny>>,
        local_epochs: Option<i64>,
    ) -> PyResult<Self> {
        let (names, items): (Vec<_>, Vec<_>) = items(loaders)?.into_iter().unzip();
        let given = weights.filter(|w| w.is_truthy().unwrap_or(false));
        let pairs = match given {
            Some(w) => items_of(w)?,
            None => Vec::new(),
        };
        let text: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        let repr = given.map_or(Ok(String::new()), |w| w.repr().map(|r| r.to_string()))?;
        let lens = if strategy == "federated_blocks" {
            items
                .iter()
                .map(|l| l.len())
                .collect::<PyResult<Vec<_>>>()?
        } else {
            vec![0; items.len()]
        };
        let req = Request {
            strategy,
            names: &text,
            weights: &pairs,
            weights_repr: &repr,
            local_epochs,
        };
        let plan = Plan::new(&req, &lens).map_err(fault)?;
        let weights = match given {
            Some(w) => w.clone().unbind(),
            None => {
                let default = PyDict::new(py);
                for name in &names {
                    default.set_item(name, 1.0)?;
                }
                default.into_any().unbind()
            }
        };
        Ok(MultiDomainLoader {
            loaders: loaders.clone().unbind(),
            items: items.into_iter().map(Bound::unbind).collect(),
            names: names.into_iter().map(Bound::unbind).collect(),
            weights,
            strategy: strategy.to_string(),
            plan,
        })
    }

    fn __iter__(&self, py: Python<'_>) -> MultiDomainPass {
        MultiDomainPass::new(py, &self.plan, &self.items, &self.names, None)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.plan.len(&self.lens(py)?))
    }

    #[getter]
    fn loaders(&self, py: Python<'_>) -> Py<PyAny> {
        self.loaders.clone_ref(py)
    }

    #[getter]
    fn names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.names.iter().map(|n| n.bind(py)))
    }

    #[getter]
    fn weights(&self, py: Python<'_>) -> Py<PyAny> {
        self.weights.clone_ref(py)
    }

    #[getter]
    fn strategy(&self) -> &str {
        &self.strategy
    }

    /// Round robin: the domain names visited in one cycle (the owner's `_schedule`).
    #[getter]
    fn schedule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            self.plan.schedule.iter().map(|&d| self.names[d].bind(py)),
        )
    }

    /// The validation half is per-site too (`data_builder` reads this).
    #[getter]
    fn per_domain_validation(&self) -> bool {
        self.plan.mode == Mode::Federated
    }

    #[getter]
    fn local_epochs(&self) -> PyResult<usize> {
        self.federated("local_epochs")?;
        Ok(self.plan.local_epochs)
    }

    fn block_length(&self, py: Python<'_>, name: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.federated("block_length")?;
        let loader = self.loaders.bind(py).get_item(name)?;
        Ok(self.plan.local_epochs * loader.len()?)
    }

    /// Samples per client, the FedAvg weight `n_k`.
    fn client_sizes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.federated("client_sizes")?;
        let out = PyDict::new(py);
        for (name, loader) in self.names.iter().zip(&self.items) {
            out.set_item(name, loader.bind(py).getattr("dataset")?.len()?)?;
        }
        Ok(out)
    }
}

/// `weights` as `(name, weight)` pairs.
fn items_of(map: &Bound<'_, PyAny>) -> PyResult<Vec<(String, f64)>> {
    items(map)?
        .into_iter()
        .map(|(k, v)| Ok((k.to_string(), v.extract()?)))
        .collect()
}

/// `ChainedDomainLoader(loaders)`: each site's loader in turn, `on_site(name)` before a site's
/// first batch.
#[pyclass(name = "ChainedDomainLoader", module = "spectramr_io")]
pub struct ChainedDomainLoader {
    loaders: Py<PyAny>,
    items: Vec<Py<PyAny>>,
    names: Vec<Py<PyString>>,
    plan: Plan,
    pub(super) on_site: Option<Py<PyAny>>,
}

impl ChainedDomainLoader {
    pub(super) fn on_site(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.on_site.as_ref().map(|f| f.clone_ref(py))
    }
}

#[pymethods]
impl ChainedDomainLoader {
    #[new]
    fn new(loaders: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (names, items): (Vec<_>, Vec<_>) = items(loaders)?.into_iter().unzip();
        let plan = Plan::chained(items.len()).map_err(fault)?;
        Ok(ChainedDomainLoader {
            loaders: loaders.clone().unbind(),
            items: items.into_iter().map(Bound::unbind).collect(),
            names: names.into_iter().map(Bound::unbind).collect(),
            plan,
            on_site: None,
        })
    }

    fn __iter__(slf: &Bound<'_, Self>) -> MultiDomainPass {
        let py = slf.py();
        let this = slf.borrow();
        MultiDomainPass::new(
            py,
            &this.plan,
            &this.items,
            &this.names,
            Some(slf.clone().unbind()),
        )
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        let lens: PyResult<Vec<usize>> = self.items.iter().map(|l| l.bind(py).len()).collect();
        Ok(self.plan.len(&lens?))
    }

    #[getter]
    fn loaders(&self, py: Python<'_>) -> Py<PyAny> {
        self.loaders.clone_ref(py)
    }

    #[getter(on_site)]
    fn get_on_site(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.on_site(py)
    }

    #[setter(on_site)]
    fn set_on_site(&mut self, f: Option<Py<PyAny>>) {
        self.on_site = f;
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MultiDomainLoader>()?;
    m.add_class::<ChainedDomainLoader>()?;
    m.add_class::<MultiDomainPass>()
}
