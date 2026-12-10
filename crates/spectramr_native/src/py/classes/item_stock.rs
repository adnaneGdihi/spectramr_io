//! A stock `SubjectsDataset` on the loader's item path (`item_pass`): its subjects, its transform
//! as one stage chain, and `load_getitem`, read once per pass.

use super::super::super::transforms::stage::{Gate, Node};
use super::image::ImageCore;
use super::stages::{self, Plan};
use super::subject::{SubjectCore, dict};
use pyo3::prelude::*;
use pyo3::types::PyList;

pub struct Stock {
    pub subjects: Py<PyList>,
    pub node: Node,
    pub load: bool,
}

impl Stock {
    /// The dataset's subjects, its transform's chain (an empty `Compose` for none) and
    /// `load_getitem`; the chain's Python steps go into `plan`.
    pub fn of(dataset: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Self> {
        let transform = dataset.getattr("_transform")?;
        let node = if transform.is_none() {
            Node::Compose {
                gate: Gate {
                    p: 1.0,
                    name: "Compose".into(),
                },
                children: Vec::new(),
            }
        } else {
            stages::node(&transform, plan)?
        };
        let subjects = dataset.getattr("_subjects")?.try_iter()?;
        Ok(Stock {
            subjects: PyList::new(dataset.py(), subjects.collect::<PyResult<Vec<_>>>()?)?.unbind(),
            node,
            load: dataset.getattr("load_getitem")?.is_truthy()?,
        })
    }

    /// Sample `i`'s subject and whether it is the dataset's own (then shared, copied before
    /// Python reads it): a subject with an image not yet loaded is deep-copied and loaded first.
    pub fn source<'py>(&self, py: Python<'py>, i: usize) -> PyResult<(Bound<'py, PyAny>, bool)> {
        let s = self.subjects.bind(py).get_item(i)?;
        let core = s.cast::<SubjectCore>()?;
        let mut loaded = true;
        for (_, v) in dict(core)?.iter() {
            if let Ok(image) = v.cast::<ImageCore>() {
                loaded &= image.get().is_loaded_flag();
            }
        }
        if loaded {
            return Ok((s, true));
        }
        let copy = py.import("copy")?.call_method1("deepcopy", (&s,))?;
        if self.load {
            copy.call_method0("load")?;
        }
        Ok((copy, false))
    }
}
