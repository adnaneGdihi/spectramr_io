//! The options of the sources that generate their items (no file). `Ty::Any` marks a float or a
//! list `Args` has no type for, which `Options` checks at the read.

use super::super::sample::args::{Spec, Ty};
use super::options::{COMPUTE, PRECISION, req};

pub const FLOW_SYNTHETIC: Spec = Spec {
    name: "flow_synthetic",
    options: &[
        req("grid", Ty::Any),
        req("voxel_size_mm", Ty::Any),
        req("frames", Ty::Int),
        req("coils", Ty::Int),
        req("vessels", Ty::Int),
        req("peak_velocity", Ty::Any),
        req("background_order", Ty::Int),
        req("background_amplitude", Ty::Any),
        req("noise_std", Ty::Any),
        req("acceleration", Ty::Any),
        req("center_fraction", Ty::Any),
        req("sampling_pattern", Ty::Text),
        req("sampling_sigma", Ty::Any),
        req("venc", Ty::Any),
        req("encoding_scheme", Ty::Text),
        req("split", Ty::Text),
    ],
};

pub const PDE_BURGERS: Spec = Spec {
    name: "pde_burgers",
    options: &[
        req("resolution", Ty::Int),
        req("length_scale", Ty::Any),
        req("smoothness", Ty::Any),
        req("run_seed", Ty::Int),
        req("split", Ty::Text),
        req("nu", Ty::Any),
        req("final_time", Ty::Any),
        req("n_steps", Ty::Int),
        PRECISION,
        COMPUTE,
    ],
};

pub const PDE_DARCY: Spec = Spec {
    name: "pde_darcy",
    options: &[
        req("resolution", Ty::Int),
        req("length_scale", Ty::Any),
        req("smoothness", Ty::Any),
        req("run_seed", Ty::Int),
        req("split", Ty::Text),
        req("f_const", Ty::Any),
        PRECISION,
        COMPUTE,
    ],
};

pub const SYNTHETIC: Spec = Spec {
    name: "synthetic",
    options: &[req("patch", Ty::Any), PRECISION, COMPUTE],
};
