//! The MKL entry points the crate calls, resolved from one `dlopen` of `libmkl_rt`, and the init
//! that pins the owner's settings before any of them runs. The C names (`MKL_CBWR_Set`, ...) are
//! what `mkl_service.h` maps `mkl_cbwr_set` and its siblings to; the lower-case exports of
//! `libmkl_rt` are the Fortran bindings, which take their arguments by reference.

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_void};

pub const INTERFACE_LP64: c_int = 0;
pub const THREADING_SEQUENTIAL: c_int = 1;
pub const CBWR_BRANCH: c_int = 1;
pub const CBWR_AUTO: c_int = 2;
pub const CBWR_AVX2: c_int = 10;
pub const CBWR_SUCCESS: c_int = 0;
pub const ROW_MAJOR: c_int = 101;
pub const NO_TRANS: c_int = 111;
pub const LOWER: c_int = 122;

type SetLayer = unsafe extern "C" fn(c_int) -> c_int;
type Cbwr = unsafe extern "C" fn(c_int) -> c_int;
type Version = unsafe extern "C" fn(*mut c_char, c_int);
/// `cblas_zherk(layout, uplo, trans, n, k, alpha, a, lda, beta, c, ldc)`, LP64 integers.
pub type Zherk = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    f64,
    *const c_void,
    c_int,
    f64,
    *mut c_void,
    c_int,
);

/// `cblas_cgemm` / `cblas_zgemm(layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c,
/// ldc)`, LP64 integers; `alpha` and `beta` point to one complex value of the matrices' precision.
pub type Gemm = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
);
/// `DftiCreateDescriptor(handle*, precision, domain, dimension, length-or-lengths*)`.
pub type DftiCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int, c_long, ...) -> c_long;
/// `DftiSetValue(handle, param, value)`; the value's C type depends on `param`.
pub type DftiSet = unsafe extern "C" fn(*mut c_void, c_int, ...) -> c_long;
/// `DftiCommitDescriptor(handle)` and `DftiFreeDescriptor(handle*)`.
pub type DftiCommit = unsafe extern "C" fn(*mut c_void) -> c_long;
pub type DftiFree = unsafe extern "C" fn(*mut *mut c_void) -> c_long;
/// `DftiComputeForward` / `DftiComputeBackward(handle, inout)` (in place).
pub type DftiCompute = unsafe extern "C" fn(*mut c_void, *mut c_void, ...) -> c_long;
pub type DftiMessage = unsafe extern "C" fn(c_long) -> *const c_char;

/// `LAPACKE_zheevr_work(layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z,
/// ldz, isuppz, work, lwork, rwork, lrwork, iwork, liwork) -> info`, LP64 integers.
pub type HeevrWork = unsafe extern "C" fn(
    c_int,
    c_char,
    c_char,
    c_char,
    c_int,
    *mut c_void,
    c_int,
    f64,
    f64,
    c_int,
    c_int,
    f64,
    *mut c_int,
    *mut f64,
    *mut c_void,
    c_int,
    *mut c_int,
    *mut c_void,
    c_int,
    *mut f64,
    c_int,
    *mut c_int,
    c_int,
) -> c_int;

/// The DFTI entry points (`mkl_dfti.h`, 2025.1).
#[derive(Clone, Copy)]
pub struct Dfti {
    pub create: DftiCreate,
    pub set: DftiSet,
    pub commit: DftiCommit,
    pub free: DftiFree,
    pub forward: DftiCompute,
    pub backward: DftiCompute,
    pub message: DftiMessage,
}

/// An opened, initialised MKL. The handle is never closed: the pointers live as long as the
/// process.
pub struct Mkl {
    pub zherk: Zherk,
    pub cgemm: Gemm,
    pub zgemm: Gemm,
    pub zheevr: HeevrWork,
    pub dfti: Dfti,
    cbwr_get: Cbwr,
    pub path: String,
    pub version: String,
}

fn dl_error() -> String {
    // SAFETY: `dlerror` returns null or a NUL-terminated string owned by libc.
    let e = unsafe { libc::dlerror() };
    if e.is_null() {
        "no dlerror message".into()
    } else {
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

/// # Safety
/// `T` must be the `extern "C"` function pointer type of the symbol `name`.
unsafe fn sym<T: Copy>(h: *mut c_void, path: &str, name: &str) -> Result<T, String> {
    assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
    let c = CString::new(name).expect("symbol names hold no NUL");
    let p = unsafe { libc::dlsym(h, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("{path} exports no {name}: {}", dl_error()));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

/// Refuses any conditional-numerical-reproducibility branch but the one asked for: AVX2 by
/// default (owner decision 2026-12-08), AUTO only under the opt-in `fastest` cbwr.
pub fn check_pin(branch: c_int, want: c_int) -> Result<(), String> {
    if branch == want {
        Ok(())
    } else {
        Err(format!(
            "MKL reports CBWR branch {branch}, not {want}: the pin did not hold"
        ))
    }
}

fn expect(what: &str, got: c_int, want: c_int) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("MKL refused {what}: asked {want}, got {got}"))
    }
}

/// Opens `path` and pins, in order, the LP64 interface, the sequential threading layer and the
/// CBWR branch `cbwr` (`CBWR_AVX2` or `CBWR_AUTO`), reading the branch back. Any step that fails
/// is the error, never a default.
pub fn load(path: &str, cbwr: c_int) -> Result<Mkl, String> {
    if path.is_empty() {
        return Err("the MKL runtime path is empty".into());
    }
    let c = CString::new(path).map_err(|_| format!("{path:?} holds a NUL byte"))?;
    // SAFETY: a NUL-terminated path; RTLD_LOCAL keeps MKL's symbols out of the global scope, so
    // it never interposes on (or is interposed by) the MKL linked into torch.
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        return Err(format!("cannot open {path}: {}", dl_error()));
    }
    // SAFETY: each type matches the prototype in `mkl_service.h` / `mkl_cblas.h` /
    // `mkl_lapacke.h` (2025.1).
    unsafe {
        let set_interface: SetLayer = sym(h, path, "MKL_Set_Interface_Layer")?;
        let set_threading: SetLayer = sym(h, path, "MKL_Set_Threading_Layer")?;
        let cbwr_set: Cbwr = sym(h, path, "MKL_CBWR_Set")?;
        let cbwr_get: Cbwr = sym(h, path, "MKL_CBWR_Get")?;
        let version: Version = sym(h, path, "MKL_Get_Version_String")?;
        let zherk: Zherk = sym(h, path, "cblas_zherk")?;
        let cgemm: Gemm = sym(h, path, "cblas_cgemm")?;
        let zgemm: Gemm = sym(h, path, "cblas_zgemm")?;
        let zheevr: HeevrWork = sym(h, path, "LAPACKE_zheevr_work")?;
        let dfti = Dfti {
            create: sym(h, path, "DftiCreateDescriptor")?,
            set: sym(h, path, "DftiSetValue")?,
            commit: sym(h, path, "DftiCommitDescriptor")?,
            free: sym(h, path, "DftiFreeDescriptor")?,
            forward: sym(h, path, "DftiComputeForward")?,
            backward: sym(h, path, "DftiComputeBackward")?,
            message: sym(h, path, "DftiErrorMessage")?,
        };
        expect(
            "the LP64 interface",
            set_interface(INTERFACE_LP64),
            INTERFACE_LP64,
        )?;
        expect(
            "the sequential threading layer",
            set_threading(THREADING_SEQUENTIAL),
            THREADING_SEQUENTIAL,
        )?;
        let r = cbwr_set(cbwr);
        if r != CBWR_SUCCESS {
            return Err(format!("mkl_cbwr_set({cbwr}) returned {r}"));
        }
        check_pin(cbwr_get(CBWR_BRANCH), cbwr)?;
        let mut buf = [0 as c_char; 256];
        version(buf.as_mut_ptr(), buf.len() as c_int);
        buf[255] = 0;
        let version = CStr::from_ptr(buf.as_ptr())
            .to_string_lossy()
            .trim()
            .to_owned();
        Ok(Mkl {
            zherk,
            cgemm,
            zgemm,
            zheevr,
            dfti,
            cbwr_get,
            path: path.to_owned(),
            version,
        })
    }
}

impl Mkl {
    /// The CBWR branch MKL runs now (read back, not the constant asked for).
    pub fn branch(&self) -> c_int {
        // SAFETY: `MKL_CBWR_Get(int) -> int`, no other effect.
        unsafe { (self.cbwr_get)(CBWR_BRANCH) }
    }
}
