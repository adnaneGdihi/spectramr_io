//! What a batch is made of on the loader's item path (`item_pass`): one sample between its lift
//! and the batch's finish, and the two shapes the batch is collated from.

use super::super::super::transforms::stage::StageCtx;
use super::chain::{PyHost, warn};
use super::collate::collate;
use super::slab::Dest;
use pyo3::prelude::*;

/// One sample between its lift and the batch's finish.
// A batch's hosts live for one job; boxing the chain would allocate once per sample instead.
#[allow(clippy::large_enum_variant)]
pub enum Host<'a> {
    Chain(PyHost<'a>, StageCtx),
    Item(Py<PyAny>),
}

/// The default collate: the lifted subjects' arrays are stacked without a hand-back, straight
/// into `dest`.
pub fn native<'py>(
    py: Python<'py>,
    hosts: &mut [Host<'_>],
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    for h in hosts.iter_mut() {
        if let Host::Chain(_, ctx) = h {
            warn(py, ctx)?;
        }
    }
    let (mut subjects, mut lifted) = (Vec::new(), Vec::new());
    for h in hosts.iter() {
        match h {
            Host::Chain(host, _) => {
                subjects.push(host.work.bind(py).clone());
                lifted.push(
                    &host
                        .lifted
                        .as_ref()
                        .expect("lifted after the chain")
                        .subject,
                );
            }
            Host::Item(item) => subjects.push(item.bind(py).clone()),
        }
    }
    let lifted = (lifted.len() == subjects.len()).then_some(&lifted[..]);
    collate(py, &subjects, lifted, dest).map(|b| b.into_any())
}

/// The samples a Python collate receives: each chain handed back into its subject.
pub fn settled<'py>(py: Python<'py>, hosts: Vec<Host<'_>>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    (hosts.into_iter())
        .map(|h| match h {
            Host::Chain(mut host, mut ctx) => {
                host.settle(py, &mut ctx)?;
                // A collate may keep or write the images: none may still share the dataset's
                // buffers (as `call_owned` before a Python step).
                let work = host.work.into_bound(py);
                work.call_method0("_plane_materialize")?;
                Ok(work)
            }
            Host::Item(item) => Ok(item.into_bound(py)),
        })
        .collect()
}
