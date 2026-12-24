//! The PyO3 classes behind `spectramr.data.plane`: torchio's container and transform protocol
//! with Rust cores. `image`/`subject` are dict subclasses holding torch tensors that share the
//! plane's buffers; `transform` is the call protocol Python subclasses extend; `stages`/`stage_args` build the
//! stock operations as `transforms::stage`s, `chain` runs them, `draws` the parameter streams, `tensor` the zero-copy bridge to torch.

mod affinity;
mod applied;
mod census_py;
pub(super) mod chain;
mod chain_api;
mod collate;
pub(crate) mod core_handles;
mod cursor;
mod draws;
mod espirit_py;
mod harmonic_basis_py;
mod image;
mod image_ops;
mod item_collate;
mod item_holes;
mod item_pass;
mod item_schedule;
mod item_slots;
mod item_stock;
mod lift;
pub(super) mod lift_entries;
mod lift_sync;
pub(super) mod link_watch;
mod loader;
mod loader_mask_py;
pub(super) mod meta_py;
mod meta_task_py;
mod multi_domain;
mod multi_domain_loader;
mod multi_domain_merge;
mod non_cartesian_py;
mod ops;
mod patches;
mod project_check;
mod queue;
mod replay_py;
mod sfc_keys_py;
pub(super) mod slab;
mod slot_check;
pub(super) mod stage_args;
mod stages;
mod subject;
mod subject_geom;
mod subject_items;
pub(super) mod tensor;
mod transform;
mod visit;
mod working;

use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<image::ImageCore>()?;
    m.add_class::<subject::SubjectCore>()?;
    m.add_class::<transform::TransformCore>()?;
    m.add_function(wrap_pyfunction!(subject_items::_plane_bind, m)?)?;
    #[cfg(feature = "parity")]
    ops::register(m)?;
    loader::register(m)?;
    patches::register(m)?;
    queue::register(m)?;
    census_py::register(m)?;
    chain_api::register(m)?;
    cursor::register(m)?;
    loader_mask_py::register(m)?;
    non_cartesian_py::register(m)?;
    espirit_py::register(m)?;
    harmonic_basis_py::register(m)?;
    #[cfg(feature = "parity")]
    core_handles::register(m)?;
    meta_task_py::register(m)?;
    sfc_keys_py::register(m)?;
    collate::register(m)?;
    link_watch::register(m)?;
    item_pass::register(m)?;
    project_check::register(m)?;
    multi_domain_loader::register(m)?;
    draws::register(m)
}
