//! The driver and libraries behind the runtime. CUDA's (`driver_cuda`) is the only one a shipped
//! build has; the `hip` feature adds one the caller installs before the first launch. A process
//! holds one driver: once anything has used it, another cannot be installed, and a driver that
//! fails to open raises instead of leaving CUDA in its place.
//!
//! The methods are the CUDA driver's calls one for one, and errors keep CUDA's call names. HIP
//! has each of them under its own name.

use super::rt::Module;
use crate::core::error::Result;
use std::ffi::c_void;
use std::sync::OnceLock;

/// A failed driver call, in the driver's own words (`debug`: its code, `text`: with description).
pub struct Fault {
    pub debug: String,
    pub text: String,
}

impl std::fmt::Debug for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.debug)
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

pub type Call<T> = std::result::Result<T, Fault>;

/// Each kernel's parameter widths, or why they could not be read.
pub type Widths = std::result::Result<Vec<usize>, String>;

/// Handles (contexts, modules, functions, streams, events) are integers.
///
/// # Safety
/// The unsafe methods pass addresses and handles to the driver unchecked: a handle must be live
/// and come from this driver, a device address must hold the bytes the call names, and the
/// device's context must be current.
#[allow(clippy::missing_safety_doc)]
pub trait Driver: Sync {
    /// What error messages call this runtime.
    fn name(&self) -> &'static str;
    /// The driver and its libraries are open.
    fn require(&self) -> Result<()>;
    /// The cubin or code object of `m` for the device of architecture `arch`.
    fn compile(&self, m: &Module, arch: (i32, i32)) -> Result<Vec<u8>>;
    /// The FFT and BLAS tables the plans and the GEMMs call; an unopened library raises.
    fn fft(&self) -> Result<&dyn Fft>;
    fn blas(&self) -> Result<&super::cublas::Cublas>;

    fn init(&self) -> Call<()>;
    fn device(&self, ordinal: i32) -> Call<i32>;
    /// The compute capability; `(0, 0)` where the vendor has none.
    fn arch(&self, dev: i32) -> Call<(i32, i32)>;
    fn total_memory(&self, dev: i32) -> Call<usize>;
    fn retain_primary(&self, dev: i32) -> Call<usize>;
    unsafe fn push_context(&self, ctx: usize) -> Call<()>;
    fn pop_context(&self);
    fn current_context(&self) -> Call<usize>;
    fn context_device(&self) -> Call<i32>;

    unsafe fn load(&self, image: &[u8]) -> Call<usize>;
    unsafe fn function(&self, module: usize, name: &str) -> Call<usize>;
    /// The widths of `m.kernels`, loaded as `funcs` from `module`.
    unsafe fn widths(&self, m: &Module, module: usize, funcs: &[usize]) -> Vec<Widths>;
    unsafe fn launch(
        &self,
        f: usize,
        blocks: (u32, u32),
        block: u32,
        stream: u64,
        args: &mut [*mut c_void],
    ) -> Call<()>;

    unsafe fn zero(&self, ptr: u64, bytes: usize, stream: u64) -> Call<()>;
    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize, stream: u64) -> Call<()>;
    unsafe fn copy_to_host(&self, dst: *mut c_void, src: u64, n: usize, stream: u64) -> Call<()>;
    unsafe fn copy_to_device(&self, dst: u64, src: *const c_void, n: usize, s: u64) -> Call<()>;
    unsafe fn synchronize(&self, stream: u64) -> Call<()>;

    fn event(&self) -> Call<usize>;
    unsafe fn record(&self, event: usize, stream: u64) -> Call<()>;
    unsafe fn event_done(&self, event: usize) -> Call<bool>;
    unsafe fn event_wait(&self, event: usize) -> Call<()>;

    /// The device that owns `ptr`, and its allocation's base and size.
    fn pointer_device(&self, ptr: u64) -> Call<i32>;
    fn allocation(&self, ptr: u64) -> Call<(u64, usize)>;
    /// Device memory for the crate's own tests; production memory is the caller's.
    #[cfg(test)]
    fn allocate(&self, bytes: usize) -> Call<u64>;
}

/// Batched complex transforms whose work area the caller owns (`plan`).
#[allow(clippy::missing_safety_doc)]
pub trait Fft: Sync {
    /// A plan of `batch` contiguous grids of `dims`, with no work area of its own, and the bytes
    /// it needs. The device's context is current.
    fn make(&self, dims: &[i32], batch: i32, double: bool) -> Result<(usize, usize)>;
    /// Run `plan` from `io.0` into `io.1` on `stream` with the work area `work`.
    unsafe fn exec(
        &self,
        plan: usize,
        stream: u64,
        work: u64,
        io: (u64, u64),
        kind: (bool, bool),
    ) -> Result<()>;
    unsafe fn destroy(&self, plan: usize);
}

static DRIVER: OnceLock<&'static dyn Driver> = OnceLock::new();

/// The process's driver: CUDA's unless another was installed first.
pub fn driver() -> &'static dyn Driver {
    *DRIVER.get_or_init(|| &super::driver_cuda::Cuda)
}

/// The name for an error message, which must not itself choose the driver.
pub fn name() -> &'static str {
    DRIVER.get().map_or("CUDA", |d| d.name())
}

/// Make `d` the process's driver, before the first call to [`driver`].
#[cfg(feature = "hip")]
pub fn install(d: &'static dyn Driver) -> Result<()> {
    DRIVER.set(d).map_err(|_| {
        crate::core::error::Error::Runtime(format!(
            "{}: this process already runs on {}; one process holds one GPU runtime",
            d.name(),
            driver().name()
        ))
    })
}
