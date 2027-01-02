//! The pure-Rust half of the library: readers, writers and kernels with no Python types, tested
//! by `cargo test --no-default-features`. Every reader implements `reader::Reader` over the one
//! `select::Selector`; `py/` turns them into Python functions.

pub mod advise;
pub mod base64;
pub mod body;
#[cfg(test)]
mod body_tests;
pub mod bruker;
mod bruker_attrs;
mod bruker_geometry;
pub mod bruker_image;
mod bruker_layout;
mod bruker_order;
pub mod cast_kernel;
pub mod cfl;
pub mod cifti;
pub mod convert;
pub mod dicom;
pub mod dicom_acq;
mod dicom_attrs;
pub mod dicom_bytes;
mod dicom_codec;
pub mod dicom_elements;
mod dicom_fill;
pub mod dicom_geometry;
mod dicom_j2k;
mod dicom_jpeg;
mod dicom_jpegls;
mod dicom_jpegls_scan;
pub mod dicom_label;
mod dicom_mosaic;
mod dicom_names;
pub mod dicom_one;
mod dicom_pixel_at;
mod dicom_pixels;
pub mod dicom_plan;
pub mod dicom_quantise;
mod dicom_rle;
pub mod dicom_series;
mod dicom_slices;
pub mod dicom_source;
mod dicom_split;
mod dicom_tags;
pub mod dicom_volumes;
pub mod dicom_write_tags;
pub mod dicom_writer;
pub mod dtype;
pub mod error;
pub mod f32_decode;
pub mod freesurfer;
pub mod fxhash;
pub mod ge;
mod ge_header;
pub mod geometry;
pub mod gifti;
mod gifti_spec;
pub mod gipl;
#[cfg(test)]
mod gipl_tests;
pub mod gzip_writer;
pub mod half;
pub mod hdf5;
mod hdf5_attrs;
pub mod hdf5_copy;
mod hdf5_copy_raw;
pub mod hdf5_data;
mod hdf5_extarray;
mod hdf5_filters;
mod hdf5_group;
#[cfg(test)]
mod hdf5_group_tests;
mod hdf5_heap;
mod hdf5_index;
pub mod hdf5_info;
pub mod hdf5_key;
pub mod hdf5_links;
pub mod hdf5_list;
mod hdf5_open;
mod hdf5_prefetch;
mod hdf5_runs;
#[cfg(test)]
mod hdf5_runs_tests;
pub mod hdf5_source;
pub mod hdf5_strings;
#[cfg(test)]
mod hdf5_tests;
pub mod hdf5_ty;
mod hdf5_types;
mod hdf5_unshuffle;
pub mod hdf5_writer;
mod hdf5_writer_attrs;
mod hdf5_writer_check;
mod hdf5_writer_chunks;
pub mod hdf5_writer_groups;
mod hdf5_writer_meta;
pub mod ismrmrd;
mod ismrmrd_attrs;
mod ismrmrd_bound;
pub(crate) mod ismrmrd_flags;
mod ismrmrd_head;
pub(super) mod ismrmrd_header;
mod ismrmrd_heap;
pub mod ismrmrd_matrix;
mod ismrmrd_slice;
pub(super) mod ismrmrd_xml;
pub mod m4raw_split;
pub mod mat;
mod mat5;
mod mat5_convert;
mod mat5_decode;
mod mat5_matrix;
mod mat5_stream;
mod mat73;
pub mod mat_list;
pub mod metaimage;
mod metaimage_header;
#[cfg(test)]
mod metaimage_tests;

mod jcampdx;
mod jcampdx_values;
mod jpeg_markers;
pub mod jpeg_read;
mod le;
pub mod limits;
pub(crate) mod lru;
#[cfg(test)]
mod m4raw_split_tests;
pub mod meta;
pub mod names;
#[cfg(test)]
mod names_sites_tests;
#[cfg(test)]
mod names_texts_tests;
pub mod nifti;
mod nifti_affine;
mod nifti_attrs;
pub mod nifti_bytes;
mod nifti_complex;
pub mod nifti_data;
mod nifti_ext;
mod nifti_fill;
mod nifti_float;
mod nifti_gzip;
mod nifti_gzip_index;
pub mod nifti_header;
mod nifti_input;
pub mod nifti_pair;
mod nifti_qform;
mod nifti_read_at;
pub mod nifti_source;
pub mod nifti_writer;
mod nifti_x87;
pub mod noise_store;
pub mod npy;
mod npy_descr;
mod npy_group;
mod npy_read;
pub mod npy_writer;
mod npz;
pub mod npz_list;
mod npz_stream;
pub mod npz_writer;
pub mod nrrd;
mod nrrd_header;
#[cfg(test)]
mod nrrd_tests;
pub mod orientation;
pub mod parrec;
mod parrec_geometry;
mod parrec_header;
pub mod philips;
mod philips_list;
pub mod pil_resize;
pub mod plane_stack;
pub mod png_luma;
pub mod png_read;
pub mod png_writer;
pub mod pt_archive;
pub mod pt_dict;
pub mod pt_dump;
pub mod pt_elem;
#[cfg(test)]
mod pt_limit_tests;
pub mod pt_list;
pub mod pt_mmap;
#[cfg(test)]
mod pt_mmap_tests;
pub mod pt_ops;
pub mod pt_pickle;
pub mod pt_read;
pub mod pt_rebuild;
pub mod pt_source;
#[cfg(test)]
mod pt_tests;
pub mod pt_value;
pub mod pt_vm;
pub mod pt_write;
#[cfg(test)]
mod pt_write_tests;
pub mod pt_zip;
pub mod publish;
pub mod py_float;
pub mod py_json;
mod py_parse;
pub mod pyrepr;
mod raw_vectors;
pub mod read_cache;
pub mod read_cache_ahead;
#[cfg(test)]
mod read_cache_ahead_tests;
mod read_cache_blocks;
pub mod read_cache_device;
mod read_cache_device_items;
#[cfg(test)]
mod read_cache_device_tests;
mod read_cache_items;
mod read_cache_memo;
#[cfg(test)]
mod read_cache_memo_tests;
pub mod read_cache_plan;
mod read_cache_racy;
#[cfg(test)]
mod read_cache_racy_tests;
mod read_cache_store;
#[cfg(test)]
mod read_cache_tests;
pub mod read_cache_tier;
#[cfg(test)]
mod read_cache_tier_tests;
pub mod reader;
pub mod refusal;
pub mod refusal_replay;
pub mod reorient;
pub mod scoped_par;
pub mod select;
mod select_lines;
pub mod sha256;
pub mod shape;
pub mod shift_store;
mod siemens_csa;
pub mod staged;
#[cfg(test)]
mod staged_tests;
pub mod strided;
mod text_header;
pub mod twix;
pub mod twix_header;
mod twix_mdh;
mod twix_meas;
mod twix_pass;
pub mod twix_pmu;
#[cfg(test)]
mod twix_tests;
mod twix_walk;
pub mod uninit;
pub mod volume_gather;
pub mod volume_select;
pub mod webp_writer;
pub mod xml_scan;
