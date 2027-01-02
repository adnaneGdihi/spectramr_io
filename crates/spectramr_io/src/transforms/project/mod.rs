//! The project's transforms (`data/transforms/`) as Rust stages, one module per family, each a
//! composition of existing kernels (`coils/`, `kernels/`, `masks/`) over `sample::Subject`. A
//! stage writes what its owner writes: images, tensor entries (`Entry::Array`), the attribute
//! sync the owner's `update_attributes` or `add_image` performs, and the same error text.
//! Peak memory: each stage's own, stated in its module.

mod acquire_spec;
pub mod acquired;
pub mod acquired_source;
pub mod b0_distortion;
pub mod b0_from_echo;
#[cfg(test)]
mod b0_units_tests;
pub mod bookkeeping;
mod bookkeeping_spec;
pub mod checks;
pub mod checks_b;
pub mod checks_c;
#[cfg(test)]
mod checks_c_tests;
#[cfg(test)]
mod checks_tests;
pub mod coil_head;
pub mod coil_head_axes;
pub mod coil_head_groups;
pub mod coil_head_phase_ref;
pub mod coil_head_scale;
pub mod coil_head_stage;
pub mod coils;
pub mod coils_spec;
pub mod combine;
pub mod combine_spec;
#[cfg(test)]
mod combine_spec_tests;
pub mod compress;
mod core_spec;
pub mod degrade;
pub mod degrade_build;
pub mod degrade_layout;
pub mod degrade_spec;
pub mod digital_twin;
pub mod double_angle_b1;
pub mod espirit_disk;
pub mod espirit_run;
pub mod espirit_stage;
pub mod federated_pair;
pub mod foreground;
pub mod frame_moves;
pub mod graph_encoding;
pub mod hardware_field;
pub mod hardware_unwarp;
pub mod harmonic_basis;
pub mod homomorphic;
pub mod intensity_aug;
pub mod intensity_rician;
pub mod joint_rotation;
pub mod kept;
pub mod kspace_norm;
pub mod kspace_scale;
pub mod layout;
mod layout_spec;
pub mod lesion;
mod lesion_spec;
pub mod lesion_tissue;
pub mod loader_mask;
pub mod marker;
pub mod meta_task;
pub mod motion_blur;
pub mod mrf_spiral;
pub mod multi_echo;
pub mod noise_gate;
pub mod noise_power;
pub mod non_cartesian;
pub(crate) mod norm_spec;
pub mod normalize;
pub mod nufft_recon;
pub mod nufft_recon_input;
pub mod nufft_recon_spec;
pub mod operator_consistent;
pub mod operator_sim;
pub mod operator_spec;
pub mod phase_residual;
pub mod physics_mask;
mod plain_spec;
pub mod qmap_ulf;
pub mod qmap_ulf_draws;
pub mod rep_decision;
pub mod rep_estimate;
pub mod rep_extras;
pub mod rep_group;
pub mod rep_layout;
pub mod rep_masking;
pub mod rep_register;
pub mod rep_register_group;
pub mod rep_spec;
pub mod rep_target;
pub mod repetition;
pub mod resample_ref;
pub mod resolution;
pub mod scout;
pub mod sfc_keys;
pub mod sfc_keys_conformal;
mod sfc_keys_spec;
pub mod sfc_keys_values;
mod shell_spec;
pub mod sim2rank;
pub mod size_memo;
pub mod slice_profile;
pub mod smart_geometric;
pub mod sync;
pub mod temporal;
#[cfg(test)]
mod tests_nufft_recon_input;
pub mod truncation;
pub mod ulf_spec;
pub mod undersample;
mod unwarp_spec;
pub mod whiten;
mod whiten_spec;

#[cfg(test)]
mod phase_residual_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_acquired_source;
#[cfg(test)]
mod tests_equispaced;
#[cfg(test)]
mod tests_espirit_disk;
#[cfg(test)]
mod tests_espirit_disk_faults;
#[cfg(test)]
mod tests_graph;
#[cfg(test)]
mod tests_hardware_unwarp;
#[cfg(test)]
mod tests_joint_rotation;
#[cfg(test)]
mod tests_joint_rotation_b;
#[cfg(test)]
mod tests_lesion;
#[cfg(test)]
mod tests_links;
#[cfg(test)]
mod tests_meta_task;
#[cfg(test)]
mod tests_non_cartesian;
#[cfg(test)]
mod tests_operator_consistent;
#[cfg(test)]
mod tests_operator_consistent_b;
#[cfg(test)]
mod tests_qmap_ulf;
#[cfg(test)]
mod tests_refusals;
#[cfg(test)]
mod tests_replay;
#[cfg(test)]
mod tests_replay_cases;
#[cfg(test)]
mod tests_replay_cases_b;
#[cfg(test)]
mod tests_replay_cases_c;
#[cfg(test)]
mod tests_replay_cases_d;
#[cfg(test)]
mod tests_replay_cases_e;
#[cfg(test)]
mod tests_replaying;
#[cfg(test)]
mod tests_rician_sites;
#[cfg(test)]
mod tests_sfc_conformal;
#[cfg(test)]
mod tests_sfc_keys;
#[cfg(test)]
mod tests_sim2rank;
#[cfg(test)]
mod tests_threads;
