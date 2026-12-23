//! The output of the partial-Fourier methods: one image per coil.

use super::super::meta::{Dim, OutputSpec};

pub const COIL_IMAGES: OutputSpec = OutputSpec {
    name: "coil_images",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coupled, Dim::Coils, Dim::Plane],
};
