//! The PyO3 binding layer: argument conversion, GIL release, error mapping and numpy buffers
//! over `core`. Readers share one mechanism (`read.rs`); each Python function is a shim.

mod alloc;
mod area;
#[cfg(feature = "cuda")]
mod area_cuda;
mod arith;
mod bart;
mod borrowed;
mod bruker;
mod buffer;
mod classes;
#[cfg(feature = "cuda")]
mod coil_ops_cuda;
mod coils;
mod coils_maps;
#[cfg(feature = "parity")]
mod coils_ref;
mod collate;
mod collate_image;
mod collate_leaf;
mod collate_sequence;
mod csm_calibrated;
#[cfg(feature = "cuda")]
mod csm_espirit_cuda;
mod csm_power;
#[cfg(feature = "cuda")]
mod csm_power_cuda;
#[cfg(feature = "cuda")]
mod cuda_arg;
#[cfg(feature = "cuda")]
mod cuda_work;
mod datasets;
mod datasets_deferred;
mod datasets_item;
mod datasets_traced;
mod degrade;
mod degrade_chain;
#[cfg(feature = "cuda")]
mod degrade_chain_cuda;
#[cfg(feature = "cuda")]
mod degrade_cuda;
mod degrade_inputs;
mod degrade_twin;
#[cfg(feature = "cuda")]
mod degrade_twin_cuda;
mod degrade_volume;
#[cfg(feature = "cuda")]
mod degrade_volume_cuda;
mod dicom;
#[cfg(feature = "cuda")]
mod eigh_cuda;
mod fft;
mod freesurfer;
mod ge;
mod grid_arg;
mod header;
#[cfg(feature = "cuda")]
mod interp_cuda;
mod ismrmrd;
mod kernels_conv;
mod kernels_resample;
mod kernels_select;
mod linalg;
#[cfg(feature = "parity")]
mod linalg_inv;
mod manifest;
mod manifest_lists;
mod masks;
mod mat;
mod math;
mod nex;
#[cfg(feature = "cuda")]
mod nex_cuda;
mod nex_files;
mod nifti;
mod noise_fit;
#[cfg(feature = "cuda")]
mod noise_fit_cuda;
mod norm;
mod norm_map;
mod norm_scale;
mod nufft;
mod parcels;
mod patient;
#[cfg(feature = "cuda")]
mod patient_cuda;
mod percentile;
mod philips;
mod plane;
mod plane_spec;
mod precision;
mod probe;
mod pt;
mod pulseq;
mod read;
mod read_cache;
mod read_cache_device;
mod readers;
#[cfg(feature = "parity")]
mod refusal;
mod reorient;
#[cfg(feature = "cuda")]
mod reorient_cuda;
#[cfg(feature = "cuda")]
mod resample_cuda;
mod rng;
mod runtime;
mod sample;
mod saturation;
#[cfg(feature = "cuda")]
mod saturation_cuda;
mod scanner_twin;
#[cfg(feature = "cuda")]
mod scanner_twin_cuda;
mod sequence;
#[cfg(feature = "cuda")]
mod sequence_cuda;
mod sequence_lines;
mod sequence_states;
mod sequence_tissue;
mod shift_store;
#[cfg(feature = "parity")]
mod solver_probe;
mod solver_steps;
#[cfg(feature = "cuda")]
mod solver_steps_cuda;
mod solver_table;
mod solvers;
#[cfg(feature = "cuda")]
mod solvers_cuda;
mod split_args;
mod split_echo;
mod split_guard;
mod split_rec;
mod splits;
mod staged;
mod streamline;
#[cfg(feature = "cuda")]
mod subject_cuda;
#[cfg(feature = "cuda")]
mod subject_run;
mod surface;
#[cfg(feature = "cuda")]
mod transform_cuda;
mod twix;
mod volumes;
mod window;
#[cfg(feature = "cuda")]
mod window_cuda;
mod writers;
mod writers_cast;
mod writers_files;
mod writers_h5;
mod writers_h5_attrs;
mod writers_h5_build;
mod writers_h5_emit;
mod writers_h5_opts;
mod writers_h5_payload;
mod writers_h5_rewrite;
mod writers_h5_types;
mod writers_webp;

use super::{core, kernels};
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

/// Modules whose every binding only the parity tests call (the `parity` feature).
#[cfg(feature = "parity")]
fn register_parity(m: &Bound<'_, PyModule>) -> PyResult<()> {
    coils_ref::register(m)?;
    linalg_inv::register(m)?;
    refusal::register(m)
}

#[pymodule]
#[pyo3(name = "_native")]
fn spectramr_io(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    register_parity(m)?;
    coils::register(m)?;
    kernels_resample::register(m)?;
    coils_maps::register(m)?;
    area::register(m)?;
    #[cfg(feature = "cuda")]
    area_cuda::register(m)?;
    masks::register(m)?;
    norm::register(m)?;
    norm_map::register(m)?;
    parcels::register(m)?;
    streamline::register(m)?;
    patient::register(m)?;
    #[cfg(feature = "cuda")]
    patient_cuda::register(m)?;
    nex::register(m)?;
    nex_files::register(m)?;
    nifti::register(m)?;
    noise_fit::register(m)?;
    header::register(m)?;
    reorient::register(m)?;
    #[cfg(feature = "cuda")]
    resample_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    interp_cuda::register(m)?;
    freesurfer::register(m)?;
    surface::register(m)?;
    dicom::register(m)?;
    readers::register(m)?;
    probe::register(m)?;
    twix::register(m)?;
    pt::register(m)?;
    bart::register(m)?;
    bruker::register(m)?;
    philips::register(m)?;
    ge::register(m)?;
    mat::register(m)?;
    read_cache::register(m)?;
    read_cache_device::register(m)?;
    ismrmrd::register(m)?;
    writers::register(m)?;
    writers_cast::register(m)?;
    writers_files::register(m)?;
    writers_h5::register(m)?;
    writers_h5_rewrite::register(m)?;
    writers_webp::register(m)?;
    shift_store::register(m)?;
    volumes::register(m)?;
    window::register(m)?;
    #[cfg(feature = "cuda")]
    window_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    coil_ops_cuda::register(m)?;
    fft::register(m)?;
    csm_calibrated::register(m)?;
    csm_power::register(m)?;
    #[cfg(feature = "cuda")]
    csm_power_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    csm_espirit_cuda::register(m)?;
    nufft::register(m)?;
    kernels_select::register(m)?;
    percentile::register(m)?;
    kernels_conv::register(m)?;
    rng::register(m)?;
    math::register(m)?;
    arith::register(m)?;
    sample::register(m)?;
    classes::register(m)?;
    precision::register(m)?;
    linalg::register(m)?;
    #[cfg(feature = "cuda")]
    eigh_cuda::register(m)?;
    datasets::register(m)?;
    datasets_deferred::register(m)?;
    plane_spec::register(m)?;
    degrade::register(m)?;
    degrade_chain::register(m)?;
    degrade_volume::register(m)?;
    #[cfg(feature = "cuda")]
    degrade_volume_cuda::register(m)?;
    splits::register(m)?;
    staged::register(m)?;
    split_guard::register(m)?;
    manifest::register(m)?;
    manifest_lists::register(m)?;
    #[cfg(feature = "cuda")]
    degrade_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    degrade_chain_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    transform_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    subject_cuda::register(m)?;
    degrade_twin::register(m)?;
    #[cfg(feature = "cuda")]
    degrade_twin_cuda::register(m)?;
    collate::register(m)?;
    pulseq::register(m)?;
    saturation::register(m)?;
    #[cfg(feature = "cuda")]
    saturation_cuda::register(m)?;
    scanner_twin::register(m)?;
    sequence::register(m)?;
    sequence_lines::register(m)?;
    sequence_states::register(m)?;
    sequence_tissue::register(m)?;
    #[cfg(feature = "cuda")]
    scanner_twin_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    sequence_cuda::register(m)?;
    solvers::register(m)?;
    solver_steps::register(m)?;
    #[cfg(feature = "parity")]
    solver_probe::register(m)?;
    #[cfg(feature = "cuda")]
    solvers_cuda::register(m)?;
    #[cfg(feature = "cuda")]
    solver_steps_cuda::register(m)?;
    runtime::register(m)
}
