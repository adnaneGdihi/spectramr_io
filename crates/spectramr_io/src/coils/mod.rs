//! Coil operations of the data layer as pure kernels (inventory section 6): coil subset and coil
//! dropout (`dropout`, `apply`), noise whitening (`kernels::linalg::zca` with `linalg::mix`), SVD
//! coil compression (`compress`), coil combinations and map normalisation (`combine`), the combines that start and end in
//! k-space (`kspace`), the
//! ESPIRiT map estimate (`espirit`) and the power-iteration estimate (`power_iter`) and its ACS-calibrated, unit-RSS form (`calibrated`). Decisions (which keys, when to run) stay with the transform
//! layer; these take arrays and write caller-owned outputs.
//!
//! Equivalence per module. Peak memory is stated in each module; none holds more than one Gram's
//! leaves or one row of scratch per thread beyond its output, except ESPIRiT (see there).

pub mod alias;
pub mod apply;
pub mod calibrated;
pub mod combine;
pub mod compress;
pub mod csm_rss;
pub mod dropout;
pub mod espirit;
mod espirit_dft;
mod espirit_pixel;
pub mod kspace;
pub mod maps_seeded;
pub mod noisefit;
pub mod power_iter;
mod power_iter_band;
pub mod sense;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_calibrated;
#[cfg(test)]
mod tests_calibrated_methods;
#[cfg(test)]
mod tests_dropout;
#[cfg(test)]
mod tests_espirit;
#[cfg(test)]
mod tests_espirit_dft;
#[cfg(test)]
mod tests_kspace;
#[cfg(test)]
mod tests_power_iter;
#[cfg(test)]
mod tests_sense;
