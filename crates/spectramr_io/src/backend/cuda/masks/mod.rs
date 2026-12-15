//! The device half of `masks/`: draws today (M5), families, timestep and budget later. Every
//! draw is a pure function of (seed, index), so the device value is bitwise the host's.

pub mod budget;
mod draw;
pub mod family;
pub mod kt;
pub mod poisson;
pub mod rep2d;
mod rep_traj;
pub mod sle;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_family;
#[cfg(test)]
mod tests_family_budget;
#[cfg(test)]
mod tests_rest;
pub mod timestep;

pub use draw::{below, keys, perm};

use crate::backend::cuda::runtime::rt::{Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "masks.cu",
    source: concat!(include_str!("../runtime/rng.cu"), include_str!("draw.cu")),
    kernels: &["dr_perm", "dr_keys", "dr_below"],
};

/// The draw kernels on `ordinal`, launched on torch's `stream`.
pub fn launch(ordinal: i32, stream: u64) -> Result<Launch> {
    Launch::new(&MODULE, ordinal, stream)
}
