//! Accelerator backends. Each launches the device bodies of the ops it supports on its own
//! runtime; CUDA is the only one built (`--features cuda`).

#[cfg(feature = "cuda")]
pub mod cuda;
