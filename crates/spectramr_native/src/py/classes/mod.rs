//! The PyO3 classes behind `spectramr.data.plane`: torchio's container and transform protocol
//! with Rust cores. `image`/`subject` are dict subclasses holding torch tensors that share the
//! plane's buffers; `transform` is the call protocol Python subclasses extend; `stages`/`stage_args` build the
//! stock operations as `transforms::stage`s, `chain` runs them, `draws` the parameter streams, `tensor` the zero-copy bridge to torch.

pub(super) mod chain;
mod chain_api;
mod collate;
mod core_handles;
mod draws;
mod espirit_py;
mod image;
mod image_ops;
mod item_pass;
mod lift;
pub(super) mod lift_entries;
mod lift_sync;
mod loader;
mod loader_mask_py;
pub(super) mod meta_py;
mod meta_task_py;
mod non_cartesian_py;
mod ops;
mod patches;
mod queue;
mod replay_py;
mod stage_args;
mod stage_args_digital_twin;
mod stage_args_project;
mod stage_args_project_b;
mod stage_args_project_c;
mod stage_args_project_check;
mod stage_args_project_d;
mod stage_args_project_e;
mod stage_args_sim2rank;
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
    ops::register(m)?;
    loader::register(m)?;
    patches::register(m)?;
    queue::register(m)?;
    chain_api::register(m)?;
    loader_mask_py::register(m)?;
    non_cartesian_py::register(m)?;
    espirit_py::register(m)?;
    core_handles::register(m)?;
    meta_task_py::register(m)?;
    collate::register(m)?;
    item_pass::register(m)?;
    stage_args_project_check::register(m)?;
    draws::register(m)
}
