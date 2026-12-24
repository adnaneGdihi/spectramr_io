//! AMD and Intel GPUs through HIP, for development only (`--features hip`, in no shipped wheel and
//! with no Python binding): the CUDA kernels compiled by hipRTC behind `prelude.cuh`, launched by
//! `backend::cuda`'s own launchers on the driver [`open`] installs. AMD's runtime is ROCm; for
//! Intel, chipStar offers the same API over OpenCL and Level Zero.
//!
//! No AMD or Intel GPU has run any of it. `docs/gpu-portability.md` says what was checked and how.

mod driver;
mod fft;
pub mod rtc;

#[cfg(test)]
mod exec_tests;
#[cfg(test)]
mod gate_tests;

use crate::backend::cuda::runtime::{cublas, driver::install};
use crate::core::error::{Error, Result};
use libloading::Library;
use std::path::{Path, PathBuf};

/// The libraries of one HIP installation, each an absolute path. For ROCm `runtime` is
/// `libamdhip64` and `rtc` `libhiprtc`; chipStar's `libCHIP` is both.
pub struct Paths {
    pub runtime: PathBuf,
    pub rtc: PathBuf,
    /// hipFFT and rocBLAS; without one, a transform or a GEMM raises.
    pub fft: Option<PathBuf>,
    pub blas: Option<PathBuf>,
}

/// Open HIP and make it this process's GPU runtime. It must come before any CUDA call, and a
/// library or symbol that is missing raises: nothing is installed and CUDA is not used instead.
pub fn open(p: &Paths) -> Result<()> {
    let blas = match &p.blas {
        Some(path) => Some(cublas::rocblas(path, library(path)?)?),
        None => None,
    };
    let fft = p.fft.as_deref().map(fft::HipFft::open).transpose()?;
    let hip = driver::Hip::open(&p.runtime, rtc::Rtc::open(&p.rtc)?, fft, blas)?;
    install(Box::leak(Box::new(hip)))
}

/// Whether the environment names a HIP runtime (`SPECTRAMR_HIP`, with `SPECTRAMR_HIPRTC` where it
/// is another file), opened on the first call: the device tests then run on it instead of CUDA.
#[cfg(test)]
pub(crate) fn opened_for_tests() -> bool {
    static OPEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let var = |k| std::env::var_os(k).map(PathBuf::from);
    *OPEN.get_or_init(|| {
        let Some(runtime) = var("SPECTRAMR_HIP") else {
            return false;
        };
        let paths = Paths {
            rtc: var("SPECTRAMR_HIPRTC").unwrap_or_else(|| runtime.clone()),
            runtime,
            fft: var("SPECTRAMR_HIPFFT"),
            blas: var("SPECTRAMR_ROCBLAS"),
        };
        open(&paths).unwrap();
        true
    })
}

fn library(path: &Path) -> Result<Library> {
    if !path.is_absolute() {
        return Err(fail(format!(
            "a library path must be absolute, got {}",
            path.display()
        )));
    }
    // SAFETY: loading runs the library's initialisers; the caller names a HIP library.
    unsafe { Library::new(path) }.map_err(|e| fail(format!("cannot open {}: {e}", path.display())))
}

fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    // SAFETY: each `T` asked for is the C signature of `name` in the HIP 7.2 headers.
    unsafe { lib.get::<T>(name.as_bytes()) }
        .map(|s| *s)
        .map_err(|e| fail(format!("symbol {name} missing: {e}")))
}

fn fail(why: String) -> Error {
    Error::Runtime(format!("HIP: {why}"))
}
