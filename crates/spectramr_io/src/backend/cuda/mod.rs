//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms, the Subject stages, the NUFFT, the
//! reorient gather, the power-iteration coil maps and the batched Hermitian eigh.
//!
//! Adding a CUDA path (each table row is appended at the END of its table):
//! - a degradation: a row in `degrade::table::OPS`; it is then `degrade:<source>/<axis>` to the
//!   dispatcher and the coverage gate;
//! - a single-output stage transform with no data check: a row in `transforms::OPS`; the Subject
//!   launcher runs it as the degenerate stage (`image` in, same shape and dtype out);
//! - a stage that writes several keys, changes a shape or dtype, or reports a data check: a
//!   description in `crate::transforms::device` (`SUBJECT`: outputs computed on the host from
//!   shapes, dtypes and options; its status `REASONS`) and its body in `subject::OPS`;
//! - then give it a row in `precision_table.rs` (its class, and the parity test that holds it there).

pub mod area;
pub mod coil_ops;
pub mod degrade;
pub mod eigh_jacobi;
pub mod eigh_large;
pub mod interp;
pub mod masks;
pub mod nex;
pub mod noisefit;
pub mod nufft;
pub mod parcels;
pub mod patient;
pub mod power_iter;
pub mod reorient;
pub mod runtime;
pub mod saturation;
pub mod scanner_twin;
pub mod sequence;
pub mod solvers;
pub mod status;
pub mod streamline;
pub mod subject;
pub mod traj;
pub mod transforms;
pub mod window;

/// Every NVRTC module the backend builds, for the compile gate. A new `static ..: Module` is added here; the gate in
/// `nvrtc_tests.rs` compiles each entry for sm_60 and sm_70 and fails when a static is missing.
#[cfg(test)]
pub(crate) static MODULES: &[&runtime::rt::Module] = &[
    &status::STATUS,
    &degrade::MODULE,
    &degrade::phys::PHYS,
    &degrade::volume::motion::MOTION,
    &degrade::volume::contrast::CONTRAST,
    &subject::sim::MODULE,
    &transforms::MODULE,
    &transforms::lanec::MODULE,
    &subject::MODULE,
    &subject::coils::MODULE,
    &subject::foreground::MODULE,
    &subject::crop_pad_stat::MODULE,
    &nufft::MODULE,
    &nufft::dcf::MODULE,
    &nufft::toeplitz::MODULE,
    &area::MODULE,
    &interp::MODULE,
    &power_iter::MODULE,
    &eigh_jacobi::MODULE,
    &eigh_large::MODULE,
    &masks::MODULE,
    &masks::rep2d::MODULE,
    &traj::MODULE,
    &masks::family::MODULE,
    &masks::budget::MODULE,
    &reorient::MODULE,
    &nex::MODULE,
    &noisefit::MODULE,
    &window::MODULE,
    &coil_ops::MODULE,
    &solvers::MODULE,
    &scanner_twin::MODULE,
    &sequence::MODULE,
    &patient::MODULE,
    &patient::growth::MODULE,
    &saturation::MODULE,
    &saturation::TEAM,
    &parcels::MODULE,
    &streamline::MODULE,
];

/// [`MODULES`] and the solver lanes' own, which each lane lists in its own file.
#[cfg(test)]
pub(crate) fn modules() -> Vec<&'static runtime::rt::Module> {
    MODULES.iter().copied().chain(solvers::modules()).collect()
}

#[cfg(test)]
mod coverage_tests;
#[cfg(test)]
mod cubin_table;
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
