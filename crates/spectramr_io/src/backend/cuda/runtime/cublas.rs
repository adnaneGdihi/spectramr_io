//! cuBLAS opened from the absolute path the caller names (torch's own `libcublas.so.12`, never a
//! system copy), once per process, with one handle per device. Every handle is pinned before
//! its first use: pedantic math (no TF32 or other reduced-precision path), atomics not allowed,
//! and a fixed-size work area that the caller's workspace provides, so a GEMM allocates nothing
//! and its result does not depend on the run. Each call binds the stream and work area under
//! the cache lock, as the cuFFT plans do (`plan`).

use super::driver::{self, driver};
use super::rt::{Launch, rt};
use crate::core::error::{Error, Result};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*mut Handle) -> c_int;
type SetPtr = unsafe extern "C" fn(Handle, *mut c_void) -> c_int;
type SetInt = unsafe extern "C" fn(Handle, c_int) -> c_int;
type SetWorkspace = unsafe extern "C" fn(Handle, *mut c_void, usize) -> c_int;
/// `cublasGetProperty(MAJOR_VERSION = 0 | MINOR_VERSION = 1 | PATCH_LEVEL = 2, value*)`.
type Property = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
/// `cublasCgemm_v2(handle, transa, transb, m, n, k, alpha*, A, lda, B, ldb, beta*, C, ldc)`.
type Cgemm = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const [f32; 2],
    *const c_void,
    c_int,
    *const c_void,
    c_int,
    *const [f32; 2],
    *mut c_void,
    c_int,
) -> c_int;

/// `cublasZgemm_v2`, [`Cgemm`] in complex128.
type Zgemm = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const [f64; 2],
    *const c_void,
    c_int,
    *const c_void,
    c_int,
    *const [f64; 2],
    *mut c_void,
    c_int,
) -> c_int;

/// `CUBLAS_PEDANTIC_MATH`, `CUBLAS_ATOMICS_NOT_ALLOWED`, `CUBLAS_OP_N`, `CUBLAS_OP_C`
/// (`cublas_api.h`, 12.x).
const PEDANTIC_MATH: c_int = 2;
const ATOMICS_NOT_ALLOWED: c_int = 0;
const OPS: (c_int, c_int) = (0, 2);
/// The work area every GEMM gets: cuBLAS's documented default below Hopper. Fixed, so the
/// kernel selection never moves with the caller's workspace.
pub const WORK_BYTES: usize = 4 << 20;

pub struct Cublas {
    pub path: PathBuf,
    pub version: i32,
    create: Create,
    set_stream: SetPtr,
    set_math: SetInt,
    set_atomics: SetInt,
    set_workspace: SetWorkspace,
    cgemm: Cgemm,
    zgemm: Zgemm,
    /// The math mode every handle is pinned to, and the values of "as is" and "adjoint".
    math: c_int,
    ops: (c_int, c_int),
    _lib: Library,
}

static LIB: OnceLock<Cublas> = OnceLock::new();

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: each `T` above is the C signature of `name` in the cuBLAS 12 headers.
    unsafe { lib.get::<T>(name) }.map(|s| *s).map_err(|e| {
        let n = String::from_utf8_lossy(&name[..name.len() - 1]);
        Error::Runtime(format!("CUDA: cuBLAS symbol {n} missing: {e}"))
    })
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Runtime(format!(
        "{}: {what} failed with cuBLAS status {status}",
        driver::name()
    )))
}

/// Open cuBLAS at `path`; a second call with the same path is a no-op, with another an error.
pub fn init(path: &Path) -> Result<&'static Cublas> {
    if !path.is_absolute() || !path.is_file() {
        return Err(Error::Runtime(format!(
            "CUDA: cuBLAS must be an absolute path to a file, got {}",
            path.display()
        )));
    }
    if let Some(l) = LIB.get() {
        if l.path == path {
            return Ok(l);
        }
        return Err(Error::Runtime(format!(
            "CUDA: cuBLAS already opened from {}; refusing {}",
            l.path.display(),
            path.display()
        )));
    }
    // SAFETY: loading runs cuBLAS's initialisers, which have no unsound effects.
    let lib = unsafe { Library::new(path) }.map_err(|e| {
        Error::Runtime(format!(
            "CUDA: cannot open cuBLAS at {}: {e}",
            path.display()
        ))
    })?;
    let prop: Property = sym(&lib, b"cublasGetProperty\0")?;
    let mut v = [0; 3];
    for (i, x) in v.iter_mut().enumerate() {
        // SAFETY: writes one integer through a valid pointer.
        check("cublasGetProperty", unsafe { prop(i as c_int, x) })?;
    }
    let version = v[0] * 10_000 + v[1] * 100 + v[2];
    let c = Cublas {
        path: path.to_path_buf(),
        version,
        create: sym(&lib, b"cublasCreate_v2\0")?,
        set_stream: sym(&lib, b"cublasSetStream_v2\0")?,
        set_math: sym(&lib, b"cublasSetMathMode\0")?,
        set_atomics: sym(&lib, b"cublasSetAtomicsMode\0")?,
        set_workspace: sym(&lib, b"cublasSetWorkspace_v2\0")?,
        cgemm: sym(&lib, b"cublasCgemm_v2\0")?,
        zgemm: sym(&lib, b"cublasZgemm_v2\0")?,
        math: PEDANTIC_MATH,
        ops: OPS,
        _lib: lib,
    };
    let _ = LIB.set(c);
    init(path)
}

/// rocBLAS, whose handle, workspace and GEMM calls take cuBLAS's arguments. Its math mode has no
/// pedantic setting: 0, the default, is the one that takes no reduced-precision path.
#[cfg(feature = "hip")]
pub fn rocblas(path: &Path, lib: Library) -> Result<Cublas> {
    Ok(Cublas {
        path: path.to_path_buf(),
        version: 0,
        create: sym(&lib, b"rocblas_create_handle\0")?,
        set_stream: sym(&lib, b"rocblas_set_stream\0")?,
        set_math: sym(&lib, b"rocblas_set_math_mode\0")?,
        set_atomics: sym(&lib, b"rocblas_set_atomics_mode\0")?,
        set_workspace: sym(&lib, b"rocblas_set_workspace\0")?,
        cgemm: sym(&lib, b"rocblas_cgemm\0")?,
        zgemm: sym(&lib, b"rocblas_zgemm\0")?,
        math: 0,
        ops: (111, 113),
        _lib: lib,
    })
}

pub fn get() -> Result<&'static Cublas> {
    LIB.get().ok_or_else(|| {
        Error::Runtime(
            "CUDA: gpu_init_cublas(path) has not been called (spectramr_io.gpu.init)".into(),
        )
    })
}

/// One pinned handle per device ordinal, as an integer (the raw pointer is not `Send`).
fn handles() -> &'static Mutex<HashMap<i32, usize>> {
    static H: OnceLock<Mutex<HashMap<i32, usize>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The device's handle, made on first use inside `_l`'s pushed primary context.
fn handle(f: &Cublas, _l: &Launch, map: &mut HashMap<i32, usize>, ordinal: i32) -> Result<Handle> {
    if let Some(&h) = map.get(&ordinal) {
        return Ok(h as Handle);
    }
    let mut h: Handle = std::ptr::null_mut();
    // SAFETY: `h` outlives the calls; the context `_l` pushed is current.
    unsafe {
        check("cublasCreate", (f.create)(&mut h))?;
        check("cublasSetMathMode", (f.set_math)(h, f.math))?;
        check(
            "cublasSetAtomicsMode",
            (f.set_atomics)(h, ATOMICS_NOT_ALLOWED),
        )?;
    }
    map.insert(ordinal, h as usize);
    Ok(h)
}

/// A column-major `C (m x n) = A (m x k) B (k x n)` on the stream: `a`, `b`, `c` are device
/// pointers with leading dimensions `ld`, `work` at least [`WORK_BYTES`].
pub fn cgemm(
    l: &Launch,
    ordinal: i32,
    dims: (usize, usize, usize),
    a: (u64, usize),
    b: (u64, usize),
    c: (u64, usize),
    work: u64,
) -> Result<()> {
    cgemm_by(l, ordinal, dims, a, (b, false), c, work)
}

/// [`cgemm`], or with `adjoint` `C = A B^H` of `B (n x k)`.
pub fn cgemm_by(
    l: &Launch,
    ordinal: i32,
    (m, n, k): (usize, usize, usize),
    (a, lda): (u64, usize),
    ((b, ldb), adjoint): ((u64, usize), bool),
    (c, ldc): (u64, usize),
    work: u64,
) -> Result<()> {
    let f = driver().blas()?;
    let int = |v: usize| {
        c_int::try_from(v)
            .map_err(|_| Error::Unsupported(format!("cuBLAS dimension {v} exceeds 32 bits")))
    };
    let (m, n, k, lda, ldb, ldc) = (int(m)?, int(n)?, int(k)?, int(lda)?, int(ldb)?, int(ldc)?);
    let mut map = handles()
        .lock()
        .map_err(|_| rt("cuBLAS handles", "poisoned"))?;
    let h = handle(f, l, &mut map, ordinal)?;
    let p = |v: u64| v as usize as *mut c_void;
    let (one, zero) = ([1.0f32, 0.0], [0.0f32, 0.0]);
    // SAFETY: a live handle, caller-vouched device buffers; the held lock serialises the handle.
    unsafe {
        check("cublasSetStream", (f.set_stream)(h, p(l.stream())))?;
        check(
            "cublasSetWorkspace",
            (f.set_workspace)(h, p(work), WORK_BYTES),
        )?;
        check(
            "cublasCgemm",
            (f.cgemm)(
                h,
                f.ops.0,
                if adjoint { f.ops.1 } else { f.ops.0 },
                m,
                n,
                k,
                &one,
                p(a),
                lda,
                p(b),
                ldb,
                &zero,
                p(c),
                ldc,
            ),
        )
    }
}

/// The column-major complex128 `C (n x n) = A^H A` of `A (k x n)` at `a`, `ld = k`, on the stream.
pub fn zgram(
    l: &Launch,
    ordinal: i32,
    (n, k): (usize, usize),
    a: u64,
    c: u64,
    work: u64,
) -> Result<()> {
    let at = (a, k, true);
    zgemm(
        (l, ordinal),
        (n, n, k),
        (1.0, 0.0),
        at,
        (a, k, false),
        (c, n),
        work,
    )
}

/// Column-major `C (m x n) = alpha op(A) op(B) + beta C` in complex128 with real `alpha` and
/// `beta`; each operand is `(pointer, leading dimension, conjugate transpose)`.
pub fn zgemm(
    (l, ordinal): (&Launch, i32),
    (m, n, k): (usize, usize, usize),
    (alpha, beta): (f64, f64),
    (a, lda, ah): (u64, usize, bool),
    (b, ldb, bh): (u64, usize, bool),
    (c, ldc): (u64, usize),
    work: u64,
) -> Result<()> {
    let f = driver().blas()?;
    let int = |v: usize| {
        c_int::try_from(v)
            .map_err(|_| Error::Unsupported(format!("cuBLAS dimension {v} exceeds 32 bits")))
    };
    let (m, n, k, lda, ldb, ldc) = (int(m)?, int(n)?, int(k)?, int(lda)?, int(ldb)?, int(ldc)?);
    let mut map = handles()
        .lock()
        .map_err(|_| rt("cuBLAS handles", "poisoned"))?;
    let h = handle(f, l, &mut map, ordinal)?;
    let p = |v: u64| v as usize as *mut c_void;
    let op = |h: bool| if h { f.ops.1 } else { f.ops.0 };
    let (alpha, beta) = ([alpha, 0.0], [beta, 0.0]);
    // SAFETY: a live handle, caller-vouched device buffers; the held lock serialises the handle.
    unsafe {
        check("cublasSetStream", (f.set_stream)(h, p(l.stream())))?;
        check(
            "cublasSetWorkspace",
            (f.set_workspace)(h, p(work), WORK_BYTES),
        )?;
        check(
            "cublasZgemm",
            (f.zgemm)(
                h,
                op(ah),
                op(bh),
                m,
                n,
                k,
                &alpha,
                p(a),
                lda,
                p(b),
                ldb,
                &beta,
                p(c),
                ldc,
            ),
        )
    }
}
