//! Accelerator backends. Each launches the device bodies of the ops it supports on its own
//! runtime; CUDA is the only one shipped (`--features cuda`), and `hip` is for development.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;
