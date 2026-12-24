//! Lane: k-space calibration (GRAPPA, SPIRiT).
//!
//! These methods have two phases: `calib` fits weights on a calibration block (windows, Gram matrix
//! in complex128, regularised Hermitian solve), and the weights are then applied once (GRAPPA) or
//! become an [`Operator`](super::ops::Operator) `G - I` for `cg` (SPIRiT). Their
//! `outputs` are coil data, `[Coupled, Coils, Plane]`. The calibration block comes from the mask, or
//! from an array of the row.
//!
//! `epi_ghost.rs` removes the EPI Nyquist ghost from reference lines.
//!
//! `grappa_gfactor.rs` maps the g-factor of those weights.
//!
//! Two more parts: `vcc.rs` (with `vcc_maps.rs`) doubles the coil array with virtual conjugate
//! coils, and `sms.rs` (with `slice_grappa.rs`) separates simultaneous multi-slice planes.
//!
//! `stencil.rs` fits and applies kernels over arbitrary offsets: `pars.rs`, `smash.rs`
//! and the polynomial kernel of `grappa`. `pils.rs` and `unfold.rs` separate aliases
//! by where a coil sees and by when a frame samples.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/` (`kspace`, `vcc`,
//! `sms`); see `solvers/mod.rs` for how a part is added.

mod ac_loraks;
pub mod augment;
mod augment_cpu;
mod blocks;
pub mod calib;
mod calib_cpu;
pub mod epi_ghost;
mod fitting;
pub mod geometry;
mod ghost_cpu;
mod ghost_lines;
mod giraf;
mod gmap_cpu;
mod grappa;
mod grappa_apply;
mod grappa_checks;
pub mod grappa_gfactor;
mod grappa_options;
mod grappa_poly;
mod grappa_refit;
pub mod grog;
mod grog_cpu;
mod l1_spirit;
mod lattice;
mod lifted;
mod mirrored;
pub(crate) mod noise;
mod noise_cpu;
pub mod nullspace;
mod nullspace_cpu;
pub mod poles;
mod pars;
mod pils;
mod pruno;
mod raster;
pub mod sense_unfold;
mod sense_unfold_cpu;
mod slice_grappa;
mod smash;
mod smash_lines;
pub mod sms;
mod sms_cpu;
mod sms_op;
mod sms_sense;
pub mod spirit;
pub mod spirit_op;
pub(super) mod spirit_pocs;
pub mod stencil;
mod stencil_cpu;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_calibration;
#[cfg(test)]
mod tests_giraf;
#[cfg(test)]
mod tests_pruno;
#[cfg(test)]
mod tests_sms;
#[cfg(test)]
mod tests_sms_sense;
#[cfg(test)]
mod tests_spirit;
#[cfg(test)]
mod tests_vcc;
mod unfold;
pub mod vcc;
mod vcc_maps;

use super::meta::{Dim, OutputSpec};

/// Everything a backend provides for the lane.
pub trait Ops:
    calib::Ops
    + augment::Ops
    + sms::Ops
    + nullspace::Ops
    + sense_unfold::Ops
    + grog::Ops
    + epi_ghost::Ops
    + grappa_gfactor::Ops
    + stencil::Ops
{
}
impl<T> Ops for T where
    T: calib::Ops
        + augment::Ops
        + sms::Ops
        + nullspace::Ops
        + sense_unfold::Ops
        + grog::Ops
        + epi_ghost::Ops
        + grappa_gfactor::Ops
        + stencil::Ops
{
}

/// Coil k-space, the output of the lane's methods.
pub const KSPACE: OutputSpec = OutputSpec {
    name: "kspace",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coupled, Dim::Coils, Dim::Plane],
};

super::methods::methods! { epi_ghost, grappa, grappa_gfactor, grog, pruno, ac_loraks, sense_unfold, slice_grappa, sms_sense, spirit, spirit_pocs, l1_spirit, vcc, vcc_maps, giraf, smash, pils, pars, unfold }
