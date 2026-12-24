//! The HIP driver behind the runtime: `cuda::runtime::driver::Driver` call for call.

use super::fft::HipFft;
use super::rtc::{Rtc, Target, WIDTHS};
use super::{fail, library, sym};
use crate::backend::cuda::runtime::cublas::Cublas;
use crate::backend::cuda::runtime::driver::{Call, Driver, Fault, Fft, Widths};
use crate::backend::cuda::runtime::rt::Module;
use crate::backend::cuda::runtime::{cubin_cache, params};
use crate::core::error::{Error, Result};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_uint, c_void};
use std::path::Path;

/// Contexts, modules, functions, streams, events and device addresses are all pointers.
type Ptr = *mut c_void;
type Status = i32;

/// `hipErrorNotReady`, `hipEventDisableTiming`, `HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL`.
const NOT_READY: Status = 600;
const DISABLE_TIMING: c_uint = 2;
const DEVICE_ORDINAL: i32 = 9;

/// The entry points as one table: the field, its symbol and its C signature.
macro_rules! table {
    ($($field:ident = $name:literal: ($($arg:ty),*);)*) => {
        struct Table { $($field: unsafe extern "C" fn($($arg),*) -> Status,)* }
        impl Table {
            fn of(lib: &Library) -> Result<Table> {
                Ok(Table { $($field: sym(lib, $name)?,)* })
            }
        }
    };
}

table! {
    init = "hipInit": (c_uint);
    device = "hipDeviceGet": (*mut i32, i32);
    total_mem = "hipDeviceTotalMem": (*mut usize, i32);
    retain = "hipDevicePrimaryCtxRetain": (*mut Ptr, i32);
    push = "hipCtxPushCurrent": (Ptr);
    pop = "hipCtxPopCurrent": (*mut Ptr);
    current = "hipCtxGetCurrent": (*mut Ptr);
    ctx_device = "hipCtxGetDevice": (*mut i32);
    load = "hipModuleLoadData": (*mut Ptr, *const c_void);
    function = "hipModuleGetFunction": (*mut Ptr, Ptr, *const c_char);
    global = "hipModuleGetGlobal": (*mut Ptr, *mut usize, Ptr, *const c_char);
    launch = "hipModuleLaunchKernel": (Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut Ptr, *mut Ptr);
    memset = "hipMemsetD8Async": (Ptr, u8, usize, Ptr);
    copy = "hipMemcpyDtoDAsync": (Ptr, Ptr, usize, Ptr);
    to_host = "hipMemcpyDtoHAsync": (Ptr, Ptr, usize, Ptr);
    to_device = "hipMemcpyHtoDAsync": (Ptr, *const c_void, usize, Ptr);
    sync = "hipStreamSynchronize": (Ptr);
    event = "hipEventCreateWithFlags": (*mut Ptr, c_uint);
    record = "hipEventRecord": (Ptr, Ptr);
    query = "hipEventQuery": (Ptr);
    wait = "hipEventSynchronize": (Ptr);
    pointer = "hipPointerGetAttribute": (Ptr, i32, Ptr);
    range = "hipMemGetAddressRange": (*mut Ptr, *mut usize, Ptr);
}

pub(super) struct Hip {
    t: Table,
    #[cfg(test)]
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> Status,
    error_name: unsafe extern "C" fn(Status) -> *const c_char,
    /// chipStar: the compiler emits SPIR-V.
    spirv: bool,
    rtc: Rtc,
    fft: Option<HipFft>,
    blas: Option<Cublas>,
    _lib: Library,
}

fn p(v: u64) -> Ptr {
    v as usize as Ptr
}

impl Hip {
    pub(super) fn open(
        path: &Path,
        rtc: Rtc,
        fft: Option<HipFft>,
        blas: Option<Cublas>,
    ) -> Result<Hip> {
        let lib = library(path)?;
        Ok(Hip {
            t: Table::of(&lib)?,
            #[cfg(test)]
            malloc: sym(&lib, "hipMalloc")?,
            error_name: sym(&lib, "hipGetErrorName")?,
            // Exported by chipStar only.
            spirv: sym::<Ptr>(&lib, "hipGetBackendNativeHandles").is_ok(),
            rtc,
            fft,
            blas,
            _lib: lib,
        })
    }

    fn ok(&self, status: Status) -> Call<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: returns a static string for any code.
        let name = unsafe { CStr::from_ptr((self.error_name)(status)) };
        let text = name.to_string_lossy().into_owned();
        Err(Fault {
            debug: text.clone(),
            text,
        })
    }
}

fn name(s: &str) -> Call<CString> {
    CString::new(s).map_err(|e| Fault {
        debug: format!("{e:?}"),
        text: e.to_string(),
    })
}

// SAFETY of the blocks below: each passes its arguments through under the trait's contract, and
// writes only through references to locals.
impl Driver for Hip {
    fn name(&self) -> &'static str {
        "HIP"
    }

    fn require(&self) -> Result<()> {
        Ok(())
    }

    fn compile(&self, m: &Module, _arch: (i32, i32)) -> Result<Vec<u8>> {
        // The cache's file names carry an NVRTC build and an sm_ architecture.
        if cubin_cache::is_on()? {
            return Err(Error::Unsupported(
                "HIP: the kernel cache holds CUDA modules only; turn it off (set_kernel_cache(None))"
                    .into(),
            ));
        }
        let target = if self.spirv {
            Target::Spirv
        } else {
            Target::Device
        };
        self.rtc.compile(m, &target)
    }

    fn fft(&self) -> Result<&dyn Fft> {
        let f = self.fft.as_ref().map(|f| f as &dyn Fft);
        f.ok_or_else(|| fail("no FFT library was opened; hipFFT is needed here".into()))
    }

    fn blas(&self) -> Result<&Cublas> {
        let b = self.blas.as_ref();
        b.ok_or_else(|| fail("no BLAS library was opened; rocBLAS is needed here".into()))
    }

    fn init(&self) -> Call<()> {
        self.ok(unsafe { (self.t.init)(0) })
    }

    fn device(&self, ordinal: i32) -> Call<i32> {
        let mut dev = 0;
        self.ok(unsafe { (self.t.device)(&mut dev, ordinal) })?;
        Ok(dev)
    }

    fn arch(&self, _dev: i32) -> Call<(i32, i32)> {
        Ok((0, 0))
    }

    fn total_memory(&self, dev: i32) -> Call<usize> {
        let mut n = 0;
        self.ok(unsafe { (self.t.total_mem)(&mut n, dev) })?;
        Ok(n)
    }

    fn retain_primary(&self, dev: i32) -> Call<usize> {
        let mut ctx = std::ptr::null_mut();
        self.ok(unsafe { (self.t.retain)(&mut ctx, dev) })?;
        Ok(ctx as usize)
    }

    unsafe fn push_context(&self, ctx: usize) -> Call<()> {
        self.ok(unsafe { (self.t.push)(ctx as Ptr) })
    }

    fn pop_context(&self) {
        let mut old = std::ptr::null_mut();
        let _ = unsafe { (self.t.pop)(&mut old) };
    }

    fn current_context(&self) -> Call<usize> {
        let mut ctx = std::ptr::null_mut();
        self.ok(unsafe { (self.t.current)(&mut ctx) })?;
        Ok(ctx as usize)
    }

    fn context_device(&self) -> Call<i32> {
        let mut dev = -1;
        self.ok(unsafe { (self.t.ctx_device)(&mut dev) })?;
        Ok(dev)
    }

    unsafe fn load(&self, image: &[u8]) -> Call<usize> {
        let mut m = std::ptr::null_mut();
        self.ok(unsafe { (self.t.load)(&mut m, image.as_ptr().cast()) })?;
        Ok(m as usize)
    }

    unsafe fn function(&self, module: usize, kernel: &str) -> Call<usize> {
        let (mut f, c) = (std::ptr::null_mut(), name(kernel)?);
        self.ok(unsafe { (self.t.function)(&mut f, module as Ptr, c.as_ptr()) })?;
        Ok(f as usize)
    }

    unsafe fn widths(&self, m: &Module, module: usize, _funcs: &[usize]) -> Vec<Widths> {
        let read = || -> Call<Vec<u8>> {
            let (mut at, mut bytes, c) = (std::ptr::null_mut(), 0usize, name(WIDTHS)?);
            self.ok(unsafe { (self.t.global)(&mut at, &mut bytes, module as Ptr, c.as_ptr()) })?;
            let mut v = vec![0u8; bytes];
            let null = std::ptr::null_mut();
            self.ok(unsafe { (self.t.to_host)(v.as_mut_ptr().cast(), at, bytes, null) })?;
            self.ok(unsafe { (self.t.sync)(null) })?;
            Ok(v)
        };
        match read() {
            Ok(v) => params::from_table(&v, m.kernels.len())
                .into_iter()
                .map(Ok)
                .collect(),
            Err(e) => vec![Err(format!("HIP: {} of {}: {e}", WIDTHS, m.name)); m.kernels.len()],
        }
    }

    unsafe fn launch(
        &self,
        f: usize,
        (x, y): (u32, u32),
        block: u32,
        stream: u64,
        args: &mut [Ptr],
    ) -> Call<()> {
        let (f, s, a) = (f as Ptr, p(stream), args.as_mut_ptr());
        let none = std::ptr::null_mut();
        self.ok(unsafe { (self.t.launch)(f, x, y, 1, block, 1, 1, 0, s, a, none) })
    }

    unsafe fn zero(&self, ptr: u64, bytes: usize, stream: u64) -> Call<()> {
        self.ok(unsafe { (self.t.memset)(p(ptr), 0, bytes, p(stream)) })
    }

    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize, stream: u64) -> Call<()> {
        self.ok(unsafe { (self.t.copy)(p(dst), p(src), bytes, p(stream)) })
    }

    unsafe fn copy_to_host(&self, dst: Ptr, src: u64, n: usize, stream: u64) -> Call<()> {
        self.ok(unsafe { (self.t.to_host)(dst, p(src), n, p(stream)) })
    }

    unsafe fn copy_to_device(&self, dst: u64, src: *const c_void, n: usize, s: u64) -> Call<()> {
        self.ok(unsafe { (self.t.to_device)(p(dst), src, n, p(s)) })
    }

    unsafe fn synchronize(&self, stream: u64) -> Call<()> {
        self.ok(unsafe { (self.t.sync)(p(stream)) })
    }

    fn event(&self) -> Call<usize> {
        let mut ev = std::ptr::null_mut();
        self.ok(unsafe { (self.t.event)(&mut ev, DISABLE_TIMING) })?;
        Ok(ev as usize)
    }

    unsafe fn record(&self, event: usize, stream: u64) -> Call<()> {
        self.ok(unsafe { (self.t.record)(event as Ptr, p(stream)) })
    }

    unsafe fn event_done(&self, event: usize) -> Call<bool> {
        match unsafe { (self.t.query)(event as Ptr) } {
            NOT_READY => Ok(false),
            s => self.ok(s).map(|()| true),
        }
    }

    unsafe fn event_wait(&self, event: usize) -> Call<()> {
        self.ok(unsafe { (self.t.wait)(event as Ptr) })
    }

    fn pointer_device(&self, ptr: u64) -> Call<i32> {
        let mut ord = -1i32;
        let out = std::ptr::from_mut(&mut ord).cast();
        self.ok(unsafe { (self.t.pointer)(out, DEVICE_ORDINAL, p(ptr)) })?;
        Ok(ord)
    }

    fn allocation(&self, ptr: u64) -> Call<(u64, usize)> {
        let (mut base, mut size) = (std::ptr::null_mut(), 0usize);
        self.ok(unsafe { (self.t.range)(&mut base, &mut size, p(ptr)) })?;
        Ok((base as u64, size))
    }

    #[cfg(test)]
    fn allocate(&self, bytes: usize) -> Call<u64> {
        let mut at = std::ptr::null_mut();
        self.ok(unsafe { (self.malloc)(&mut at, bytes) })?;
        Ok(at as u64)
    }
}
