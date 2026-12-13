//! `MultiDomainPass`: one epoch of a multi-domain loader, the owner's generator. The loaders are
//! the Python objects (a `SubjectsLoader`, whose `iter` starts a native pass), so a restart is
//! `iter(loader)` again and its pass counter, shuffle and draws move exactly as under the owners.
//! The plan and the walk are `batch::balance` and `batch::balance_run`; this file holds the
//! streams and renders each step as the owner's dict. `domain_labelled`'s concatenation is
//! `torch.cat` (`multi_domain_merge`): the same ATen kernel the owner ran, on the batch's own
//! device, so it needs no kernel of its own.

use super::multi_domain_loader::ChainedDomainLoader;
use super::multi_domain_merge::{mapping, merge};
use crate::batch::balance::Plan;
use crate::batch::balance_run::{Driver, Emit, Source, Stop};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyString};

/// The domains' streams: `iter(loader)` on start, `next` on pull.
struct Streams {
    loaders: Vec<Py<PyAny>>,
    iters: Vec<Option<Py<PyIterator>>>,
}

impl Source for Streams {
    type Item = Py<PyAny>;
    type Err = PyErr;

    fn start(&mut self, d: usize) -> PyResult<()> {
        Python::attach(|py| {
            self.iters[d] = Some(self.loaders[d].bind(py).try_iter()?.unbind());
            Ok(())
        })
    }

    fn pull(&mut self, d: usize) -> PyResult<Option<Py<PyAny>>> {
        Python::attach(|py| {
            let Some(it) = &self.iters[d] else {
                return Err(PyRuntimeError::new_err("a domain stream was not started"));
            };
            match it.bind(py).clone().next() {
                None => Ok(None),
                Some(batch) => batch.map(|b| Some(b.unbind())),
            }
        })
    }

    fn len(&mut self, d: usize) -> PyResult<usize> {
        Python::attach(|py| self.loaders[d].bind(py).len())
    }
}

/// One epoch: the generator of the owner's `__iter__`, started on its first `next`.
#[pyclass(name = "MultiDomainPass", module = "spectramr_io")]
pub struct MultiDomainPass {
    driver: Driver,
    streams: Streams,
    names: Vec<Py<PyString>>,
    chained: Option<Py<ChainedDomainLoader>>,
    started: bool,
    done: bool,
}

const NO_CONSUMER: &str = "per-site validation loader iterated with no on_site consumer; the \
    strategy must swap each site's model in (FederatedRoundController.use_site)";

impl MultiDomainPass {
    pub(super) fn new(
        py: Python<'_>,
        plan: &Plan,
        loaders: &[Py<PyAny>],
        names: &[Py<PyString>],
        chained: Option<Py<ChainedDomainLoader>>,
    ) -> Self {
        MultiDomainPass {
            driver: Driver::new(plan.clone()),
            streams: Streams {
                loaders: loaders.iter().map(|l| l.clone_ref(py)).collect(),
                iters: loaders.iter().map(|_| None).collect(),
            },
            names: names.iter().map(|n| n.clone_ref(py)).collect(),
            chained,
            started: false,
            done: false,
        }
    }

    fn name<'py>(&self, py: Python<'py>, d: usize) -> &Bound<'py, PyString> {
        self.names[d].bind(py)
    }

    /// The owner's dict for one step; None for a chained site announcement (handled here).
    fn render(&self, py: Python<'_>, emit: Emit<Py<PyAny>>) -> PyResult<Option<Py<PyAny>>> {
        let out = match emit {
            Emit::Domain(d, batch) => {
                let out = PyDict::new(py);
                out.set_item("domain", self.name(py, d))?;
                out.set_item("batch", batch)?;
                out.into_any()
            }
            Emit::Composite(batches) => {
                let out = PyDict::new(py);
                for (d, batch) in batches.into_iter().enumerate() {
                    out.set_item(self.name(py, d), batch)?;
                }
                out.into_any()
            }
            Emit::Merged(source, target) => merge(py, source.bind(py), target.bind(py))?,
            Emit::Block { domain, item, end } => {
                let batch = item.bind(py);
                if !batch.is_instance(mapping(py)?)? {
                    return Err(PyTypeError::new_err(format!(
                        "client {} yields {}; federated_blocks tags collated dict batches",
                        self.name(py, domain).repr()?,
                        batch.get_type().name()?
                    )));
                }
                let out = PyDict::new(py);
                out.call_method1("update", (batch,))?;
                out.set_item("federated_client", self.name(py, domain))?;
                out.set_item("federated_block_end", end)?;
                out.into_any()
            }
            Emit::Site(d) => {
                let owner = self.chained.as_ref().map(|c| c.borrow(py).on_site(py));
                let Some(Some(on_site)) = owner else {
                    return Err(PyRuntimeError::new_err(NO_CONSUMER));
                };
                on_site.bind(py).call1((self.name(py, d),))?;
                return Ok(None);
            }
            Emit::Item(batch) => return Ok(Some(batch)),
        };
        Ok(Some(out.unbind()))
    }

    fn advance(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if !self.started {
            self.started = true;
            let unset = self
                .chained
                .as_ref()
                .is_some_and(|c| c.borrow(py).on_site.is_none());
            if unset {
                return Err(PyRuntimeError::new_err(NO_CONSUMER));
            }
        }
        loop {
            match self.driver.advance(&mut self.streams) {
                Ok(None) => return Ok(None),
                Ok(Some(emit)) => {
                    if let Some(batch) = self.render(py, emit)? {
                        return Ok(Some(batch));
                    }
                }
                Err(Stop::Source(e)) => return Err(e),
                Err(Stop::Exhausted(d)) => {
                    return Err(PyRuntimeError::new_err(format!(
                        "the loader of domain {} yielded no batch after a restart (it is empty \
                         or shorter than its len)",
                        self.name(py, d).repr()?
                    )));
                }
            }
        }
    }
}

#[pymethods]
impl MultiDomainPass {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.done {
            return Ok(None);
        }
        let out = self.advance(py);
        if !matches!(out, Ok(Some(_))) {
            self.done = true;
            self.streams.iters.iter_mut().for_each(|it| *it = None);
        }
        out
    }

    /// End the epoch: the domains' passes are released.
    fn close(&mut self) {
        self.done = true;
        self.streams.iters.iter_mut().for_each(|it| *it = None);
    }
}
