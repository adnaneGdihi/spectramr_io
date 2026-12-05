//! The PyO3 classes behind `spectramr.data.plane`: torchio's container and transform protocol
//! with Rust cores. `image`/`subject` are dict subclasses holding torch tensors that share the
//! plane's buffers; `transform` is the call protocol Python subclasses extend; `ops` is the
//! pixel work of the stock operations (`transforms::`), `fill` its pad constants, `draws` the
//! parameter streams, `tensor` the zero-copy bridge to torch.

mod chain;
mod collate;
mod draws;
mod fill;
mod filters;
mod image;
mod image_ops;
mod item_pass;
mod lift;
mod loader;
mod ops;
mod patches;
mod stages;
mod subject;
mod subject_geom;
mod subject_items;
mod tensor;
mod transform;
mod warp;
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
    warp::register(m)?;
    filters::register(m)?;
    chain::register(m)?;
    collate::register(m)?;
    item_pass::register(m)?;
    draws::register(m)
}
