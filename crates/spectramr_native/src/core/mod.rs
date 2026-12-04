//! The pure-Rust half of the library: readers, writers and kernels with no Python types, tested
//! by `cargo test --no-default-features`. Every reader implements `reader::Reader` over the one
//! `select::Selector`; `py/` turns them into Python functions.

pub mod abs_kernel;
pub mod body;
pub mod convert;
pub mod dicom;
mod dicom_pixels;
pub mod dicom_plan;
pub mod dtype;
pub mod error;
pub mod geometry;
pub mod gzip_writer;
pub mod hdf5;
pub mod hdf5_data;
mod hdf5_filters;
mod hdf5_index;
mod hdf5_open;
pub mod hdf5_source;
#[cfg(test)]
mod hdf5_tests;
mod hdf5_types;
pub mod metaimage;
mod metaimage_header;
#[cfg(test)]
mod metaimage_tests;
pub mod nifti;
mod nifti_affine;
mod nifti_attrs;
mod nifti_complex;
pub mod nifti_data;
mod nifti_ext;
mod nifti_gzip;
pub mod nifti_source;
mod nifti_x87;
pub mod npy;
mod npy_read;
mod npz;
pub mod nrrd;
mod nrrd_header;
#[cfg(test)]
mod nrrd_tests;
mod npz_stream;
pub mod philox;
pub mod png_read;
pub mod png_writer;
pub mod poisson;
pub mod read_cache;
mod read_cache_store;
#[cfg(test)]
mod read_cache_tests;
pub mod reader;
pub mod scoped_par;
pub mod select;
mod text_header;
pub mod volume_select;
