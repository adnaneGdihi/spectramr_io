//! The provenance dict `split_records` returns beside the index arrays: the strategy as it was
//! understood (kind, `by`, the knobs that change what a split means), the naming rule that read
//! the patients, and the overlap it allowed.

use super::super::splits::Overlap;
use super::super::splits::naming::Naming;
use super::split_args::{Parsed, Pre, views};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn echo<'py>(
    py: Python<'py>,
    parsed: &Parsed,
    overlap: Option<Overlap>,
    naming: Naming,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match parsed {
        Parsed::Random(..) => d.set_item("kind", "random")?,
        Parsed::Loo { .. } => d.set_item("kind", "leave_one_out")?,
        Parsed::Pre(pre, test_sites, train_sites) => {
            let (by, allow) = match pre {
                Pre::Hints => ("hints", false),
                Pre::Ids(..) => ("ids", false),
                Pre::Subjects(..) => ("subjects", false),
                Pre::Indices(_, _, a) => ("indices", *a),
            };
            d.set_item("kind", "pre_split")?;
            d.set_item("by", by)?;
            d.set_item("allow_overlap", allow)?;
            d.set_item("test_sites", views(test_sites))?;
            d.set_item("train_sites", views(train_sites))?;
        }
    }
    let seen = overlap.map(|o| {
        let n = PyDict::new(py);
        n.set_item("subjects", o.subjects)
            .and_then(|()| n.set_item("files", o.files))
            .map(|()| n)
    });
    d.set_item("overlap", seen.transpose()?)?;
    d.set_item("naming", naming.as_str())?;
    Ok(d)
}
