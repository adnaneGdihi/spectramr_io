//! The PyO3 binding layer: argument conversion, GIL release, error mapping and numpy buffers
//! over `core`. Readers share one mechanism (`read.rs`); each Python function is a shim.

mod alloc;
mod arith;
mod bart;
mod classes;
mod coils;
mod coils_maps;
mod collate;
mod collate_image;
mod collate_leaf;
mod collate_sequence;
mod datasets;
mod datasets_item;
mod degrade;
mod degrade_inputs;
mod degrade_twin;
mod fft;
mod ismrmrd;
mod kernels_conv;
mod kernels_resample;
mod kernels_select;
mod linalg;
mod linalg_inv;
mod masks;
mod masks_rep;
mod masks_traj;
mod mat;
mod math;
mod nifti;
mod norm;
mod norm_map;
mod norm_scale;
mod nufft;
mod plane;
mod plane_spec;
mod poisson;
mod precision;
mod probe;
mod pt;
mod read;
mod read_cache;
mod readers;
mod refusal;
mod rng;
mod runtime;
mod sample;
mod twix;
mod volumes;
mod writers;
mod writers_cast;
mod writers_files;
mod writers_h5;
mod writers_h5_attrs;

use super::core;
use numpy::ndarray::Dimension;
use numpy::{Element, PyReadonlyArray, PyReadwriteArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn not_c_order(name: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{name} must be C-contiguous (np.ascontiguousarray / tensor.contiguous())"
    ))
}

/// `a` as a row-major slice. `as_slice` alone also accepts Fortran order and returns it in
/// memory order, which every kernel here would read as row-major: a transposed array scrambled.
fn c_slice<'a, T: Element, D: Dimension>(
    name: &str,
    a: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    if !a.is_c_contiguous() {
        return Err(not_c_order(name));
    }
    a.as_slice().map_err(|_| not_c_order(name))
}

/// [`c_slice`] for a caller-owned output.
fn c_slice_mut<'a, T: Element, D: Dimension>(
    name: &str,
    a: &'a mut PyReadwriteArray<'_, T, D>,
) -> PyResult<&'a mut [T]> {
    if !a.is_c_contiguous() {
        return Err(not_c_order(name));
    }
    a.as_slice_mut().map_err(|_| not_c_order(name))
}

#[pymodule]
fn spectramr_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    poisson::register(m)?;
    masks::register(m)?;
    norm::register(m)?;
    norm_map::register(m)?;
    nifti::register(m)?;
    readers::register(m)?;
    probe::register(m)?;
    twix::register(m)?;
    pt::register(m)?;
    bart::register(m)?;
    mat::register(m)?;
    read_cache::register(m)?;
    ismrmrd::register(m)?;
    writers::register(m)?;
    writers_cast::register(m)?;
    writers_files::register(m)?;
    writers_h5::register(m)?;
    volumes::register(m)?;
    fft::register(m)?;
    nufft::register(m)?;
    kernels_select::register(m)?;
    kernels_conv::register(m)?;
    kernels_resample::register(m)?;
    rng::register(m)?;
    math::register(m)?;
    arith::register(m)?;
    sample::register(m)?;
    classes::register(m)?;
    precision::register(m)?;
    coils::register(m)?;
    coils_maps::register(m)?;
    linalg::register(m)?;
    linalg_inv::register(m)?;
    datasets::register(m)?;
    plane_spec::register(m)?;
    refusal::register(m)?;
    degrade::register(m)?;
    degrade_twin::register(m)?;
    collate::register(m)?;
    runtime::register(m)
}
