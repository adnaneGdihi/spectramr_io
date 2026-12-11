//! The gridding NUFFT on torch's device, stream and buffers; cuFFT and NVRTC are the files
//! `libs::init` opened, the driver is cudarc's.

pub mod fft;
pub mod libs;
pub mod ops;

use super::super::super::core::error::{Error, Result};
use cudarc::driver::{result as drv, sys};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

const SOURCE: &str = include_str!("kernels.cu");
const KERNELS: [&str; 12] = [
    "nufft_taps",
    "nufft_apod",
    "nufft_scan_block",
    "nufft_scan_sums",
    "nufft_scan_add",
    "nufft_place",
    "nufft_sort",
    "nufft_pad",
    "nufft_crop",
    "nufft_interp",
    "nufft_spread_atomic",
    "nufft_spread_sorted",
];

/// A kernel argument; the launch passes the address of each.
pub(crate) enum Arg {
    P(u64),
    U(u32),
    D(f64),
}

/// One device's primary context and compiled kernels (raw driver handles as integers).
struct Device {
    ctx: usize,
    funcs: HashMap<&'static str, usize>,
    arch: (i32, i32),
}

fn devices() -> &'static Mutex<HashMap<i32, &'static Device>> {
    static D: OnceLock<Mutex<HashMap<i32, &'static Device>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn rt(what: &str, e: impl std::fmt::Debug) -> Error {
    Error::Runtime(format!("NUFFT CUDA: {what} failed: {e:?}"))
}

/// The driver library is present; cuFFT and NVRTC come from `libs::init`, which must have run.
pub fn require_libraries() -> Result<&'static libs::Libs> {
    // SAFETY: probing loads the driver library by name and calls nothing in it.
    if !unsafe { sys::is_culib_present() } {
        return Err(Error::Runtime(
            "NUFFT CUDA: the CUDA driver library (libcuda) is not loadable".into(),
        ));
    }
    libs::get()
}

/// The cubin of `kernels.cu` for `sm_{major}{minor}`, through the NVRTC `libs::init` opened.
fn compile(f: &libs::Libs, arch: (i32, i32)) -> Result<Vec<u8>> {
    let src = CString::new(SOURCE).map_err(|e| rt("source", e))?;
    let opt = CString::new(format!("--gpu-architecture=sm_{}{}", arch.0, arch.1))
        .map_err(|e| rt("option", e))?;
    let opts = [opt.as_ptr()];
    let mut prog: libs::NvrtcProgram = std::ptr::null_mut();
    let null = std::ptr::null();
    // SAFETY: every pointer outlives its call; `prog` is live until `destroy` below.
    unsafe {
        let name = c"nufft.cu".as_ptr();
        libs::check(
            "nvrtcCreateProgram",
            (f.create)(&mut prog, src.as_ptr(), name, 0, null, null),
        )?;
        let status = (f.compile)(prog, 1, opts.as_ptr());
        if status != 0 {
            let mut n = 0usize;
            let mut log = Vec::new();
            if (f.log_size)(prog, &mut n) == 0 {
                log = vec![0u8; n];
                (f.log)(prog, log.as_mut_ptr().cast::<c_char>());
            }
            (f.destroy)(&mut prog);
            let log = String::from_utf8_lossy(&log);
            return Err(rt(&format!("compile ({log})"), status));
        }
        let mut n = 0usize;
        libs::check("nvrtcGetCUBINSize", (f.cubin_size)(prog, &mut n))?;
        let mut bin = vec![0u8; n];
        libs::check("nvrtcGetCUBIN", (f.cubin)(prog, bin.as_mut_ptr().cast()))?;
        libs::check("nvrtcDestroyProgram", (f.destroy)(&mut prog))?;
        Ok(bin)
    }
}

fn device(ordinal: i32) -> Result<&'static Device> {
    let mut map = devices()
        .lock()
        .map_err(|_| rt("device cache", "poisoned"))?;
    if let Some(d) = map.get(&ordinal) {
        return Ok(d);
    }
    let f = require_libraries()?;
    drv::init().map_err(|e| rt("cuInit", e))?;
    let dev = drv::device::get(ordinal).map_err(|e| rt("cuDeviceGet", e))?;
    use sys::CUdevice_attribute::*;
    // SAFETY: `dev` came from `device::get`; the primary context is retained for the process.
    let (arch, ctx) = unsafe {
        let a = drv::device::get_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let b = drv::device::get_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        let arch = (
            a.map_err(|e| rt("attribute", e))?,
            b.map_err(|e| rt("attribute", e))?,
        );
        (
            arch,
            drv::primary_ctx::retain(dev).map_err(|e| rt("primary context", e))?,
        )
    };
    let bin = compile(f, arch)?;
    let _cur = Current::push(ctx as usize)?;
    // SAFETY: the cubin is a complete image and the context is current.
    let module =
        unsafe { drv::module::load_data(bin.as_ptr().cast()) }.map_err(|e| rt("load", e))?;
    let mut funcs = HashMap::new();
    for name in KERNELS {
        let c = CString::new(name).map_err(|e| rt("name", e))?;
        // SAFETY: `module` was loaded above and is never unloaded.
        let f = unsafe { drv::module::get_function(module, c) }.map_err(|e| rt(name, e))?;
        funcs.insert(name, f as usize);
    }
    let d: &'static Device = Box::leak(Box::new(Device {
        ctx: ctx as usize,
        funcs,
        arch,
    }));
    map.insert(ordinal, d);
    Ok(d)
}

/// The device's primary context made current for one call, the caller's restored on drop.
pub(crate) struct Current;

impl Current {
    pub(crate) fn push(ctx: usize) -> Result<Self> {
        // SAFETY: `ctx` is a retained primary context.
        unsafe { sys::cuCtxPushCurrent_v2(ctx as sys::CUcontext) }
            .result()
            .map_err(|e| rt("cuCtxPushCurrent", e))?;
        Ok(Current)
    }
}

impl Drop for Current {
    fn drop(&mut self) {
        let mut old = std::ptr::null_mut();
        // SAFETY: pops the context `push` made current.
        let _ = unsafe { sys::cuCtxPopCurrent_v2(&mut old) };
    }
}

/// A launch context: the device, its pushed context and torch's stream.
pub struct Launch {
    dev: &'static Device,
    stream: u64,
    _cur: Current,
}

impl Launch {
    pub fn new(ordinal: i32, stream: u64) -> Result<Self> {
        let dev = device(ordinal)?;
        Ok(Launch {
            dev,
            stream,
            _cur: Current::push(dev.ctx)?,
        })
    }

    pub fn arch(&self) -> (i32, i32) {
        self.dev.arch
    }

    pub fn stream(&self) -> u64 {
        self.stream
    }

    /// Enqueue `name` on the stream over a `(blocks_x, items)` grid of `block` threads.
    pub(crate) fn run(
        &self,
        name: &str,
        blocks: (u32, u32),
        block: u32,
        args: &mut [Arg],
    ) -> Result<()> {
        let f = *self
            .dev
            .funcs
            .get(name)
            .ok_or_else(|| rt(name, "unknown kernel"))?;
        let mut ptrs: Vec<*mut c_void> = args
            .iter_mut()
            .map(|a| match a {
                Arg::P(v) => std::ptr::from_mut(v).cast(),
                Arg::U(v) => std::ptr::from_mut(v).cast(),
                Arg::D(v) => std::ptr::from_mut(v).cast(),
            })
            .collect();
        // SAFETY: arguments match `kernels.cu`; the caller vouches for every device pointer.
        unsafe {
            drv::launch_kernel(
                f as sys::CUfunction,
                (blocks.0.max(1), blocks.1.max(1), 1),
                (block, 1, 1),
                0,
                self.stream as usize as sys::CUstream,
                &mut ptrs,
            )
        }
        .map_err(|e| rt(name, e))
    }

    /// Zero `bytes` at `ptr`, ordered on the stream.
    pub(crate) fn zero(&self, ptr: u64, bytes: usize) -> Result<()> {
        // SAFETY: the caller vouches for the extent.
        unsafe { drv::memset_d8_async(ptr, 0, bytes, self.stream as usize as sys::CUstream) }
            .map_err(|e| rt("memset", e))
    }
}

/// The current context and the device's primary context, as integers (interop evidence).
pub fn contexts(ordinal: i32) -> Result<(u64, u64)> {
    let dev = device(ordinal)?;
    let cur = drv::ctx::get_current().map_err(|e| rt("cuCtxGetCurrent", e))?;
    Ok((cur.map_or(0, |c| c as u64), dev.ctx as u64))
}
