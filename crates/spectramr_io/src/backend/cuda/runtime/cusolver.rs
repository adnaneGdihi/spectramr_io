//! cuSOLVER's dense Hermitian eigensolvers, opened from torch's own `libcusolver.so.11` (the
//! `ec-cusolver` measurement build only). One handle per device, bound to the caller's stream and
//! work area per call; the per-matrix `info` stays on the device. The batched Jacobi solvers
//! (`syevjBatched`) are limited to n <= 32, below every ESPIRiT Gram (n = k^2 C), so each matrix is
//! its own call: divide and conquer (`heevd`) or one-sided Jacobi (`heevj`).

use super::rt::{Launch, rt};
use crate::core::error::{Error, Result};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*mut Handle) -> c_int;
type SetStream = unsafe extern "C" fn(Handle, *mut c_void) -> c_int;
type GetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
type CreateInfo = unsafe extern "C" fn(*mut Handle) -> c_int;
/// `cusolverDn{Z,C}heevd_bufferSize(h, jobz, uplo, n, A, lda, W, lwork*)`.
type EvdSize = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *mut c_int,
) -> c_int;
/// `cusolverDn{Z,C}heevd(h, jobz, uplo, n, A, lda, W, work, lwork, info)`.
type Evd = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    *mut c_int,
) -> c_int;
/// `cusolverDn{Z,C}heevj_bufferSize(h, jobz, uplo, n, A, lda, W, lwork*, params)`.
type EvjSize = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *mut c_int,
    Handle,
) -> c_int;
/// `cusolverDn{Z,C}heevj(h, jobz, uplo, n, A, lda, W, work, lwork, info, params)`.
type Evj = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
    *mut c_int,
    Handle,
) -> c_int;

/// `CUSOLVER_EIG_MODE_VECTOR`, `CUBLAS_FILL_MODE_LOWER`.
const VECTOR: c_int = 1;
const LOWER: c_int = 0;

/// The solver and the precision of the matrix it factors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Heev {
    Evd64,
    Evd32,
    Evj64,
    Evj32,
}

impl Heev {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "syevd64" => Self::Evd64,
            "syevd32" => Self::Evd32,
            "syevj64" => Self::Evj64,
            "syevj32" => Self::Evj32,
            _ => {
                return Err(Error::Value(format!(
                    "SPECTRAMR_EC_CUSOLVER={s}: expected syevd64, syevd32, syevj64 or syevj32"
                )));
            }
        })
    }
    pub fn f32(self) -> bool {
        matches!(self, Self::Evd32 | Self::Evj32)
    }
    /// Bytes of one matrix element and of one eigenvalue.
    pub fn elem(self) -> (usize, usize) {
        if self.f32() { (8, 4) } else { (16, 8) }
    }
}

pub struct Cusolver {
    pub path: PathBuf,
    pub version: i32,
    create: Create,
    set_stream: SetStream,
    create_info: CreateInfo,
    zevd_size: EvdSize,
    cevd_size: EvdSize,
    zevd: Evd,
    cevd: Evd,
    zevj_size: EvjSize,
    cevj_size: EvjSize,
    zevj: Evj,
    cevj: Evj,
    _lib: Library,
}

static LIB: OnceLock<Cusolver> = OnceLock::new();

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: each `T` above is the C signature of `name` in the cuSOLVER 11 headers.
    unsafe { lib.get::<T>(name) }.map(|s| *s).map_err(|e| {
        let n = String::from_utf8_lossy(&name[..name.len() - 1]);
        Error::Runtime(format!("CUDA: cuSOLVER symbol {n} missing: {e}"))
    })
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Runtime(format!(
        "CUDA: {what} failed with cuSOLVER status {status}"
    )))
}

/// Open cuSOLVER at `path`; a second call with the same path is a no-op, with another an error.
pub fn init(path: &Path) -> Result<&'static Cusolver> {
    if !path.is_absolute() || !path.is_file() {
        return Err(Error::Runtime(format!(
            "CUDA: cuSOLVER must be an absolute path to a file, got {}",
            path.display()
        )));
    }
    if let Some(l) = LIB.get() {
        if l.path == path {
            return Ok(l);
        }
        return Err(Error::Runtime(format!(
            "CUDA: cuSOLVER already opened from {}; refusing {}",
            l.path.display(),
            path.display()
        )));
    }
    // SAFETY: loading runs cuSOLVER's initialisers; torch has already mapped its cuBLAS.
    let lib = unsafe { Library::new(path) }.map_err(|e| {
        Error::Runtime(format!(
            "CUDA: cannot open cuSOLVER at {}: {e}",
            path.display()
        ))
    })?;
    let get: GetVersion = sym(&lib, b"cusolverGetVersion\0")?;
    let mut version = 0;
    // SAFETY: writes one integer through a valid pointer.
    check("cusolverGetVersion", unsafe { get(&mut version) })?;
    let c = Cusolver {
        path: path.to_path_buf(),
        version,
        create: sym(&lib, b"cusolverDnCreate\0")?,
        set_stream: sym(&lib, b"cusolverDnSetStream\0")?,
        create_info: sym(&lib, b"cusolverDnCreateSyevjInfo\0")?,
        zevd_size: sym(&lib, b"cusolverDnZheevd_bufferSize\0")?,
        cevd_size: sym(&lib, b"cusolverDnCheevd_bufferSize\0")?,
        zevd: sym(&lib, b"cusolverDnZheevd\0")?,
        cevd: sym(&lib, b"cusolverDnCheevd\0")?,
        zevj_size: sym(&lib, b"cusolverDnZheevj_bufferSize\0")?,
        cevj_size: sym(&lib, b"cusolverDnCheevj_bufferSize\0")?,
        zevj: sym(&lib, b"cusolverDnZheevj\0")?,
        cevj: sym(&lib, b"cusolverDnCheevj\0")?,
        _lib: lib,
    };
    let _ = LIB.set(c);
    init(path)
}

pub fn get() -> Result<&'static Cusolver> {
    LIB.get()
        .ok_or_else(|| Error::Runtime("CUDA: gpu_init_cusolver(path) has not been called".into()))
}

/// `(handle, syevj params)` per device ordinal, as integers (raw pointers are not `Send`).
fn handles() -> &'static Mutex<HashMap<i32, (usize, usize)>> {
    static H: OnceLock<Mutex<HashMap<i32, (usize, usize)>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The device's handle and Jacobi parameters (cuSOLVER's defaults: tolerance machine epsilon,
/// 100 sweeps), made on first use inside `_l`'s pushed primary context.
fn handle(f: &Cusolver, _l: &Launch, ordinal: i32) -> Result<(Handle, Handle)> {
    let mut map = handles()
        .lock()
        .map_err(|_| rt("cuSOLVER handles", "poisoned"))?;
    if let Some(&(h, p)) = map.get(&ordinal) {
        return Ok((h as Handle, p as Handle));
    }
    let (mut h, mut p): (Handle, Handle) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: `h` and `p` outlive the calls; the context `_l` pushed is current.
    unsafe {
        check("cusolverDnCreate", (f.create)(&mut h))?;
        check("cusolverDnCreateSyevjInfo", (f.create_info)(&mut p))?;
    }
    map.insert(ordinal, (h as usize, p as usize));
    Ok((h, p))
}

fn int(v: usize) -> Result<c_int> {
    c_int::try_from(v)
        .map_err(|_| Error::Unsupported(format!("cuSOLVER dimension {v} exceeds 32 bits")))
}

/// Device work-area bytes one `n x n` solve of `kind` needs (`a`, `w`: a matrix and its values).
pub fn work_bytes(l: &Launch, ordinal: i32, kind: Heev, n: usize, a: u64, w: u64) -> Result<usize> {
    let f = get()?;
    let (h, p) = handle(f, l, ordinal)?;
    let (n, mut lw) = (int(n)?, 0);
    let (a, w) = (a as usize as *const c_void, w as usize as *const c_void);
    // SAFETY: a live handle; the size queries read no matrix data.
    let s = unsafe {
        match kind {
            Heev::Evd64 => (f.zevd_size)(h, VECTOR, LOWER, n, a, n, w, &mut lw),
            Heev::Evd32 => (f.cevd_size)(h, VECTOR, LOWER, n, a, n, w, &mut lw),
            Heev::Evj64 => (f.zevj_size)(h, VECTOR, LOWER, n, a, n, w, &mut lw, p),
            Heev::Evj32 => (f.cevj_size)(h, VECTOR, LOWER, n, a, n, w, &mut lw, p),
        }
    };
    check("heev bufferSize", s)?;
    Ok(lw.max(0) as usize * kind.elem().0)
}

/// One Hermitian eigendecomposition on the stream: `a` (column-major, lower) becomes the
/// eigenvectors, `w` the ascending eigenvalues, `info` the device status word.
#[allow(clippy::too_many_arguments)]
pub fn heev(
    l: &Launch,
    ordinal: i32,
    kind: Heev,
    n: usize,
    a: u64,
    w: u64,
    (work, bytes): (u64, usize),
    info: u64,
) -> Result<()> {
    let f = get()?;
    let (h, p) = handle(f, l, ordinal)?;
    let (n, lw) = (int(n)?, int(bytes / kind.elem().0)?);
    let q = |v: u64| v as usize as *mut c_void;
    let i = info as usize as *mut c_int;
    // SAFETY: a live handle, caller-vouched device buffers; one caller per device at a time.
    unsafe {
        check("cusolverDnSetStream", (f.set_stream)(h, q(l.stream())))?;
        let s = match kind {
            Heev::Evd64 => (f.zevd)(h, VECTOR, LOWER, n, q(a), n, q(w), q(work), lw, i),
            Heev::Evd32 => (f.cevd)(h, VECTOR, LOWER, n, q(a), n, q(w), q(work), lw, i),
            Heev::Evj64 => (f.zevj)(h, VECTOR, LOWER, n, q(a), n, q(w), q(work), lw, i, p),
            Heev::Evj32 => (f.cevj)(h, VECTOR, LOWER, n, q(a), n, q(w), q(work), lw, i, p),
        };
        check("heev", s)
    }
}
