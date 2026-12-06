//! The sample types of the data plane (SPEC-DATA-PLANE-001 §3): `Array`, `Image`, `Subject`,
//! `Batch`, the two volume layouts and the precision plan. Pure Rust, no Python types.
//!
//! Owners matched (goldens in `native/tests/goldens/`): `data/volumes/{image,subject,types,
//! encodings}.py`, `data/transforms/layout.py`, `data/precision.py`,
//! `data/collation/device_lift.py`.

pub mod array;
pub mod batch;
pub mod cast;
pub mod cast_output;
pub mod cast_output_fast;
pub mod geometry;
pub mod image;
pub mod itk_grid;
pub mod layout;
pub mod precision;
pub mod pyrepr;
pub mod subject;

#[cfg(test)]
mod tests;

pub use array::{Array, PlaneElem};
pub use batch::Batch;
pub use image::{Domain, Image, Kind};
pub use subject::{Entry, Meta, Subject};
