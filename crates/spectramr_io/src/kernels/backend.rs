//! The one owner of which library computes the kernels that have an MKL implementation (the
//! centred FFTs, the coil Gram, coil mixing, the ESPIRiT calibration eigh).
//!
//! Two typed options, fixed once per process before the first kernel asks (as the thread count):
//! - backend: `rust` (default), `mkl` (MKL must open, else every such kernel raises
//!   `NativeMklUnavailable`; never the hand-written code instead) or `auto` (MKL when the build
//!   has the `mkl` feature, the CPU is Intel and the library opens, else Rust; what it chose and
//!   why is stamped).
//! - cbwr: `avx2` (default; MKL's AVX2 code path and one FFT routing table on every node, so gen9
//!   and gen10 agree bitwise) or `fastest` (`MKL_CBWR=AUTO`: MKL's widest path and the AVX-512
//!   rows of the table, results may differ across node families).
//!
//! Read from `set_backend` or, when it was never called, `SPECTRAMR_IO_BACKEND` and
//! `SPECTRAMR_IO_MKL_CBWR`; an unknown value raises. Within the MKL backend each call site still
//! routes by a static, measured table (e.g. `fft::route`), never by a run-time timing.

use super::super::core::error::{Error, Result};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const BACKEND_ENV: &str = "SPECTRAMR_IO_BACKEND";
pub const CBWR_ENV: &str = "SPECTRAMR_IO_MKL_CBWR";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Rust,
    Mkl,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cbwr {
    Avx2,
    Fastest,
}

impl Backend {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "rust" => Ok(Self::Rust),
            "mkl" => Ok(Self::Mkl),
            "auto" => Ok(Self::Auto),
            _ => Err(Error::Value(format!(
                "backend {s:?} is not one of 'rust', 'mkl', 'auto'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Mkl => "mkl",
            Self::Auto => "auto",
        }
    }
}

impl Cbwr {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "avx2" => Ok(Self::Avx2),
            "fastest" => Ok(Self::Fastest),
            _ => Err(Error::Value(format!(
                "MKL cbwr {s:?} is not one of 'avx2', 'fastest'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Avx2 => "avx2",
            Self::Fastest => "fastest",
        }
    }
}

/// The requested options and what they resolved to.
#[derive(Clone, Debug)]
pub struct Selection {
    pub requested: Backend,
    pub cbwr: Cbwr,
    /// `Ok(true)`: MKL runs; `Ok(false)`: Rust runs; `Err`: MKL was required and cannot open.
    pub mkl: std::result::Result<bool, String>,
    pub reason: String,
}

static ASKED: OnceLock<(Backend, Cbwr)> = OnceLock::new();
static RESOLVED: OnceLock<Selection> = OnceLock::new();
static FIXED: AtomicBool = AtomicBool::new(false);

/// Fix the options for the process. Only before the first kernel resolved them, and only once.
pub fn set_backend(backend: &str, cbwr: &str) -> Result<()> {
    let b = Backend::parse(backend)?;
    let c = Cbwr::parse(cbwr)?;
    if FIXED.load(Ordering::SeqCst) || ASKED.set((b, c)).is_err() {
        return Err(Error::Runtime(
            "backend already fixed by an earlier call; set it once, first".into(),
        ));
    }
    Ok(())
}

fn from_env() -> Result<(Backend, Cbwr)> {
    let get = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_owned());
    Ok((
        Backend::parse(&get(BACKEND_ENV, "rust"))?,
        Cbwr::parse(&get(CBWR_ENV, "avx2"))?,
    ))
}

/// The requested cbwr, fixing the options (MKL's loader pins it before any MKL call).
pub fn cbwr() -> Result<Cbwr> {
    Ok(asked()?.1)
}

fn asked() -> Result<(Backend, Cbwr)> {
    FIXED.store(true, Ordering::SeqCst);
    match ASKED.get() {
        Some(a) => Ok(*a),
        None => {
            let a = from_env()?;
            Ok(*ASKED.get_or_init(|| a))
        }
    }
}

#[cfg(feature = "mkl")]
fn open() -> std::result::Result<(), String> {
    super::mkl::lib().map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(not(feature = "mkl"))]
fn open() -> std::result::Result<(), String> {
    Err("this build has no `mkl` feature".into())
}

/// The process's resolved selection (opens MKL on first call when it was asked for).
pub fn selection() -> Result<&'static Selection> {
    if let Some(s) = RESOLVED.get() {
        return Ok(s);
    }
    let (requested, cbwr) = asked()?;
    let (mkl, reason) = match requested {
        Backend::Rust => (Ok(false), "requested".to_owned()),
        Backend::Mkl => match open() {
            Ok(()) => (Ok(true), "requested".to_owned()),
            Err(m) => (Err(m.clone()), m),
        },
        Backend::Auto => {
            let (mkl, reason) = auto(intel_cpu(), open);
            (Ok(mkl), reason)
        }
    };
    Ok(RESOLVED.get_or_init(|| Selection {
        requested,
        cbwr,
        mkl,
        reason,
    }))
}

/// What `auto` picks: the MKL routes (`fft::route`) were measured on Intel CPUs only, so another
/// vendor's CPU runs Rust without opening MKL.
fn auto(intel: bool, open: impl FnOnce() -> std::result::Result<(), String>) -> (bool, String) {
    if !intel {
        return (false, "auto: Rust, because this is not an Intel CPU".into());
    }
    match open() {
        Ok(()) => (true, "auto: MKL opened".into()),
        Err(m) => (false, format!("auto: Rust, because {m}")),
    }
}

/// Whether CPUID names this processor `GenuineIntel`.
fn intel_cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // `__cpuid` is `unsafe` at the crate's minimum Rust and safe on newer ones.
        #[allow(unused_unsafe)]
        // SAFETY: every x86_64 CPU has CPUID leaf 0.
        let r = unsafe { std::arch::x86_64::__cpuid(0) };
        [r.ebx, r.edx, r.ecx].map(u32::to_le_bytes) == [*b"Genu", *b"ineI", *b"ntel"]
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the MKL implementation runs; raises when MKL was required and cannot open.
pub fn use_mkl() -> Result<bool> {
    if let Some(f) = FORCE.with(std::cell::Cell::get) {
        return Ok(f);
    }
    selection()?
        .mkl
        .clone()
        .map_err(|m| Error::MklUnavailable(format!("native MKL unavailable: {m}")))
}

/// Runs `f` with the MKL implementation forced on or off on this thread only (tests and the
/// parity bindings compare the two in one process). Kernel workers spawned by `f` inherit nothing,
/// which is right: every call site reads [`use_mkl`] once, on the calling thread.
pub fn scoped<R>(mkl: bool, f: impl FnOnce() -> R) -> R {
    let old = FORCE.with(|c| c.replace(Some(mkl)));
    let r = f();
    FORCE.with(|c| c.set(old));
    r
}

/// Names every setting here that changes the bits of a result, for a cache kept across processes:
/// MKL's bits are not the Rust kernels', and `cbwr=fastest` follows the CPU.
pub fn bits_id() -> Result<String> {
    if !use_mkl()? {
        return Ok("rust".into());
    }
    let cbwr = cbwr()?;
    let wide = super::fft::route::wide(cbwr);
    Ok(format!("mkl {} {wide}", cbwr.name()))
}

/// What was asked, what runs and why, for provenance.
pub fn provenance() -> Result<Vec<(&'static str, String)>> {
    let s = selection()?;
    let runs = match &s.mkl {
        Ok(true) => "mkl",
        Ok(false) => "rust",
        Err(_) => "unavailable",
    };
    Ok(vec![
        ("backend_requested", s.requested.name().into()),
        ("backend", runs.into()),
        ("backend_reason", s.reason.clone()),
        ("mkl_cbwr_requested", s.cbwr.name().into()),
        ("fft_route", super::fft::route::DESCRIPTION.into()),
        (
            "fft_route_isa",
            if super::fft::route::wide(s.cbwr) {
                "avx512"
            } else {
                "avx2"
            }
            .into(),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_values_are_refused_never_defaulted() {
        assert_eq!(Backend::parse("mkl").unwrap(), Backend::Mkl);
        assert_eq!(Cbwr::parse("fastest").unwrap(), Cbwr::Fastest);
        for bad in ["", "MKL", "openblas", "rust "] {
            assert!(Backend::parse(bad).is_err(), "{bad:?}");
        }
        for bad in ["", "AVX2", "avx512", "auto"] {
            assert!(Cbwr::parse(bad).is_err(), "{bad:?}");
        }
        assert!(set_backend("cuda", "avx2").is_err());
    }

    #[test]
    fn auto_opens_mkl_on_intel_only() {
        assert!(auto(true, || Ok(())).0);
        assert!(!auto(true, || Err("absent".into())).0);
        let (mkl, reason) = auto(false, || panic!("MKL opened off Intel"));
        assert!(!mkl && reason.contains("not an Intel CPU"), "{reason}");
    }

    #[test]
    fn scoped_forces_this_thread_and_restores() {
        assert!(scoped(true, || use_mkl().unwrap()));
        assert!(!scoped(false, || use_mkl().unwrap()));
        assert!(scoped(true, || scoped(false, || !use_mkl().unwrap())
            && use_mkl().unwrap()));
    }
}
