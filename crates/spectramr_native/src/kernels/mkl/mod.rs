//! Intel MKL behind the opt-in `mkl` cargo feature (owner decisions 2026-12-08): the sequential
//! threading layer (parallelism stays in `scoped_par`), `MKL_CBWR=AVX2` set at init and read
//! back, float64 `zherk` for the coil Gram, float64 `zheevd` for the ESPIRiT calibration eigh and
//! `cgemm`/`zgemm` for coil mixing. `libmkl_rt` is opened at run time from the path the build
//! baked in (`build.rs`) or `SPECTRAMR_MKL_RT`; when it cannot be opened or refuses a pin, every
//! MKL kernel raises `Error::MklUnavailable` (`NativeMklUnavailable`) and never falls back to the
//! hand-written code.

pub mod eigh;
pub mod ffi;
pub mod gram;
pub mod mix;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_eigh;
#[cfg(test)]
mod tests_mix;

use super::super::core::error::{Error, Result};
use ffi::Mkl;
use std::sync::OnceLock;

pub const PATH_ENV: &str = "SPECTRAMR_MKL_RT";
/// `libmkl_rt.so.2` under the `MKLROOT` the build saw.
pub const BUILD_PATH: &str = env!("SPECTRAMR_MKL_RT_BUILD");

static LIB: OnceLock<std::result::Result<Mkl, String>> = OnceLock::new();

/// `SPECTRAMR_MKL_RT` when set (an empty value is refused by `ffi::load`), else [`BUILD_PATH`].
pub fn library_path() -> String {
    std::env::var(PATH_ENV).unwrap_or_else(|_| BUILD_PATH.to_owned())
}

/// The process's MKL, opened and pinned on first use. A failure is kept and raised on every call.
pub fn lib() -> Result<&'static Mkl> {
    LIB.get_or_init(|| ffi::load(&library_path()))
        .as_ref()
        .map_err(|m| Error::MklUnavailable(format!("native MKL unavailable: {m}")))
}

fn branch_name(b: i32) -> String {
    match b {
        ffi::CBWR_AVX2 => "AVX2".into(),
        ffi::CBWR_AUTO => "AUTO".into(),
        other => other.to_string(),
    }
}

/// What ran, for provenance: library path and version, layers, and the CBWR branch read back.
pub fn provenance() -> Result<Vec<(&'static str, String)>> {
    let m = lib()?;
    Ok(vec![
        ("library", m.path.clone()),
        ("version", m.version.clone()),
        ("interface_layer", "lp64".into()),
        ("threading_layer", "sequential".into()),
        ("cbwr", branch_name(m.branch())),
        ("gram", "zherk".into()),
        ("espirit_calibration_eigh", "zheevd".into()),
        ("mix", "cgemm/zgemm".into()),
    ])
}
