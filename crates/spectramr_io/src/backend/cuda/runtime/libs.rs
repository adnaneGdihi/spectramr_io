//! cuFFT and NVRTC opened from the absolute paths the caller names, once per process.
//!
//! cudarc's loaders try the unversioned `libcufft.so` first, which on Sabine is the
//! `/share/apps/cuda-12.9` copy rather than the one torch mapped, so two cuFFTs end up in one process.
//! The caller (the Python backend) passes torch's own files and every call goes through them;
//! the NUFFT and the degrade stage share them.

use crate::core::error::{Error, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub type CufftHandle = c_int;
pub type NvrtcProgram = *mut c_void;

type PlanMany = unsafe extern "C" fn(
    *mut CufftHandle,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    c_int,
    *mut c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type Create0 = unsafe extern "C" fn(*mut CufftHandle) -> c_int;
type SetAuto = unsafe extern "C" fn(CufftHandle, c_int) -> c_int;
type MakePlanMany = unsafe extern "C" fn(
    CufftHandle,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    c_int,
    *mut c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut usize,
) -> c_int;
type SetWorkArea = unsafe extern "C" fn(CufftHandle, *mut c_void) -> c_int;
type PlanDestroy = unsafe extern "C" fn(CufftHandle) -> c_int;
type SetStream = unsafe extern "C" fn(CufftHandle, *mut c_void) -> c_int;
type ExecC2C = unsafe extern "C" fn(CufftHandle, *mut c_void, *mut c_void, c_int) -> c_int;
type CufftVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
type Create = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type Compile = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
type Size = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
type Bytes = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
type Destroy = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;
type NvrtcVersion = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;

/// `CUFFT_C2C` and `CUFFT_Z2Z` from `cufft.h`.
pub const CUFFT_C2C: c_int = 0x29;
pub const CUFFT_Z2Z: c_int = 0x69;

/// The resolved entry points; the libraries stay open for the life of the process.
pub struct Libs {
    pub cufft_path: PathBuf,
    pub nvrtc_path: PathBuf,
    pub cufft_version: i32,
    pub nvrtc_version: (i32, i32),
    pub plan_many: PlanMany,
    pub set_stream: SetStream,
    /// `cufftCreate`, `cufftSetAutoAllocation`, `cufftMakePlanMany`, `cufftSetWorkArea`: plans
    /// whose work area the caller (torch) owns.
    pub plan_create: Create0,
    pub set_auto_allocation: SetAuto,
    pub make_plan_many: MakePlanMany,
    pub set_work_area: SetWorkArea,
    /// `cufftDestroy`: an evicted plan releases its metadata.
    pub plan_destroy: PlanDestroy,
    pub exec_c2c: ExecC2C,
    pub exec_z2z: ExecC2C,
    pub nvrtc: Nvrtc,
    _cufft: Library,
}

/// NVRTC's entry points, apart so a compile check needs the library and no device.
pub struct Nvrtc {
    pub create: Create,
    pub compile: Compile,
    pub log_size: Size,
    pub log: Bytes,
    pub cubin_size: Size,
    pub cubin: Bytes,
    pub destroy: Destroy,
    _lib: Library,
}

impl Nvrtc {
    fn of(lib: Library) -> Result<Nvrtc> {
        Ok(Nvrtc {
            create: sym(&lib, b"nvrtcCreateProgram\0")?,
            compile: sym(&lib, b"nvrtcCompileProgram\0")?,
            log_size: sym(&lib, b"nvrtcGetProgramLogSize\0")?,
            log: sym(&lib, b"nvrtcGetProgramLog\0")?,
            cubin_size: sym(&lib, b"nvrtcGetCUBINSize\0")?,
            cubin: sym(&lib, b"nvrtcGetCUBIN\0")?,
            destroy: sym(&lib, b"nvrtcDestroyProgram\0")?,
            _lib: lib,
        })
    }

    /// NVRTC alone, at `path`.
    pub fn open(path: &Path) -> Result<Nvrtc> {
        Nvrtc::of(open(path, "NVRTC")?)
    }
}

static LIBS: OnceLock<Libs> = OnceLock::new();

/// A path that can never be opened is refused before the once-per-process comparison, so the
/// refusal does not depend on whether another caller initialised first.
fn check_path(path: &Path, what: &str) -> Result<()> {
    if !path.is_absolute() {
        return Err(Error::Runtime(format!(
            "CUDA: the {what} path must be absolute, got {}",
            path.display()
        )));
    }
    if !path.is_file() {
        return Err(Error::Runtime(format!(
            "CUDA: cannot open {what} at {}: no such file",
            path.display()
        )));
    }
    Ok(())
}

fn open(path: &Path, what: &str) -> Result<Library> {
    check_path(path, what)?;
    // SAFETY: loading runs the library's initialisers; cuFFT and NVRTC have no unsound ones.
    unsafe { Library::new(path) }.map_err(|e| {
        Error::Runtime(format!(
            "CUDA: cannot open {what} at {}: {e}",
            path.display()
        ))
    })
}

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: each `T` above is the C signature of `name` in the CUDA 12 headers.
    unsafe { lib.get::<T>(name) }.map(|s| *s).map_err(|e| {
        let n = String::from_utf8_lossy(&name[..name.len() - 1]);
        Error::Runtime(format!("CUDA: symbol {n} missing: {e}"))
    })
}

fn load(cufft_path: &Path, nvrtc_path: &Path) -> Result<Libs> {
    let cufft = open(cufft_path, "cuFFT")?;
    let nvrtc = open(nvrtc_path, "NVRTC")?;
    let cv: CufftVersion = sym(&cufft, b"cufftGetVersion\0")?;
    let nv: NvrtcVersion = sym(&nvrtc, b"nvrtcVersion\0")?;
    let (mut c, mut a, mut b) = (0, 0, 0);
    // SAFETY: both write plain integers through valid pointers.
    let (rc, rn) = unsafe { (cv(&mut c), nv(&mut a, &mut b)) };
    if rc != 0 || rn != 0 {
        return Err(Error::Runtime(format!(
            "CUDA: version query failed (cufft {rc}, nvrtc {rn})"
        )));
    }
    Ok(Libs {
        cufft_path: cufft_path.to_path_buf(),
        nvrtc_path: nvrtc_path.to_path_buf(),
        cufft_version: c,
        nvrtc_version: (a, b),
        plan_many: sym(&cufft, b"cufftPlanMany\0")?,
        set_stream: sym(&cufft, b"cufftSetStream\0")?,
        plan_create: sym(&cufft, b"cufftCreate\0")?,
        set_auto_allocation: sym(&cufft, b"cufftSetAutoAllocation\0")?,
        make_plan_many: sym(&cufft, b"cufftMakePlanMany\0")?,
        set_work_area: sym(&cufft, b"cufftSetWorkArea\0")?,
        plan_destroy: sym(&cufft, b"cufftDestroy\0")?,
        exec_c2c: sym(&cufft, b"cufftExecC2C\0")?,
        exec_z2z: sym(&cufft, b"cufftExecZ2Z\0")?,
        nvrtc: Nvrtc::of(nvrtc)?,
        _cufft: cufft,
    })
}

/// Open both libraries; a second call with the same paths is a no-op, with others an error.
pub fn init(cufft_path: &Path, nvrtc_path: &Path) -> Result<&'static Libs> {
    check_path(cufft_path, "cuFFT")?;
    check_path(nvrtc_path, "NVRTC")?;
    if let Some(l) = LIBS.get() {
        if l.cufft_path == cufft_path && l.nvrtc_path == nvrtc_path {
            return Ok(l);
        }
        return Err(Error::Runtime(format!(
            "CUDA: already initialised with {} and {}; refusing {} and {}",
            l.cufft_path.display(),
            l.nvrtc_path.display(),
            cufft_path.display(),
            nvrtc_path.display()
        )));
    }
    let libs = load(cufft_path, nvrtc_path)?;
    // A racing init with other paths loses here and is reported by the comparison above.
    let _ = LIBS.set(libs);
    init(cufft_path, nvrtc_path)
}

/// The libraries `init` opened, or an error saying it has not run.
pub fn get() -> Result<&'static Libs> {
    LIBS.get().ok_or_else(|| {
        Error::Runtime(
            "CUDA: nufft2d_cuda_init or gpu_init(cufft_path, nvrtc_path) has not been called"
                .into(),
        )
    })
}

/// A non-zero status as an error naming the call.
pub fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Runtime(format!(
        "CUDA: {what} failed with status {status}"
    )))
}
