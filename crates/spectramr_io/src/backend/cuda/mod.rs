//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms, the Subject stages, the NUFFT, the
//! reorient gather and the power-iteration coil maps.
//!
//! Adding a CUDA path (each table row is appended at the END of its table):
//! - a degradation: a row in `degrade::table::OPS`; it is then `degrade:<source>/<axis>` to the
//!   dispatcher and the coverage gate;
//! - a single-output stage transform with no data check: a row in `transforms::OPS`; the Subject
//!   launcher runs it as the degenerate stage (`image` in, same shape and dtype out);
//! - a stage that writes several keys, changes a shape or dtype, or reports a data check: a
//!   description in `crate::transforms::device` (`SUBJECT`: outputs computed on the host from
//!   shapes, dtypes and options; its status `REASONS`) and its body in `subject::OPS`;
//! - then delete its row from `coverage_missing.rs::MISSING` and lower `CEILING` by one, and give
//!   it a row in `precision_table.rs` (its class, and the parity test that holds it there).

pub mod area;
pub mod degrade;
pub mod interp;
pub mod masks;
pub mod nex;
pub mod noisefit;
pub mod nufft;
pub mod power_iter;
pub mod reorient;
pub mod runtime;
pub mod status;
pub mod subject;
pub mod traj;
pub mod transforms;
pub mod window;

/// Every NVRTC module the backend builds, for the compile gate. A new `static ..: Module` is added here; the gate in
/// `nvrtc_tests.rs` compiles each entry for sm_60 and sm_70 and fails when a static is missing.
#[cfg(test)]
pub(crate) static MODULES: [&runtime::rt::Module; 23] = [
    &status::STATUS,
    &degrade::MODULE,
    &degrade::phys::PHYS,
    &subject::sim::MODULE,
    &transforms::MODULE,
    &transforms::lanec::MODULE,
    &subject::MODULE,
    &subject::coils::MODULE,
    &subject::foreground::MODULE,
    &nufft::MODULE,
    &nufft::dcf::MODULE,
    &area::MODULE,
    &interp::MODULE,
    &power_iter::MODULE,
    &masks::MODULE,
    &masks::rep2d::MODULE,
    &traj::MODULE,
    &masks::family::MODULE,
    &masks::budget::MODULE,
    &reorient::MODULE,
    &nex::MODULE,
    &noisefit::MODULE,
    &window::MODULE,
];

#[cfg(test)]
mod coverage_tests;
#[cfg(test)]
mod nvrtc_tests;
#[cfg(test)]
mod precision_plants;
#[cfg(test)]
mod precision_scan;
#[cfg(test)]
mod precision_tests;
#[cfg(test)]
mod source_gates;
