//! One NVRTC module per kernel source and device, compiled once and cached, launched on torch's
//! stream inside the device's primary context: the runtime the NUFFT and the degrade stage share.

use crate::backend::cuda::runtime::{cubin_cache, libs, params, staging};
use crate::core::error::{Error, Result};
use cudarc::driver::{result as drv, sys};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

/// A kernel source and the entry points it must export.
pub struct Module {
    pub name: &'static str,
    pub source: &'static str,
    pub kernels: &'static [&'static str],
}

/// A kernel argument; the launch passes the address of each.
#[derive(Clone, Copy)]
pub enum Arg {
    P(u64),
    U(u32),
    D(f64),
    F(f32),
    L(u64),
    /// A `u32` argument that did not fit (`common::u`): `run` refuses it.
    Over(u64),
}

/// One device's primary context and one module's compiled kernels (raw handles as integers).
struct Device {
    ctx: usize,
    funcs: HashMap<&'static str, usize>,
    /// Each kernel's parameter widths ([`params`]), or why they could not be read.
    widths: HashMap<&'static str, std::result::Result<Vec<usize>, String>>,
    arch: (i32, i32),
}

type Key = (&'static str, i32);

fn devices() -> &'static Mutex<HashMap<Key, &'static Device>> {
    static D: OnceLock<Mutex<HashMap<Key, &'static Device>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn rt(what: &str, e: impl std::fmt::Debug) -> Error {
    Error::Runtime(format!("CUDA: {what} failed: {e:?}"))
}

/// The driver library is present; cuFFT and NVRTC come from `libs::init`, which must have run.
pub fn require_libraries() -> Result<&'static libs::Libs> {
    // SAFETY: probing loads the driver library by name and calls nothing in it.
    if !unsafe { sys::is_culib_present() } {
        return Err(Error::Runtime(
            "CUDA: the CUDA driver library (libcuda) is not loadable".into(),
        ));
    }
    libs::get()
}

/// The cubin of `m` for `sm_{major}{minor}`, through the NVRTC `libs::init` opened.
/// The fixed NVRTC flags. The float mode is spelled out, not left to NVRTC's defaults: no FTZ,
/// IEEE div and sqrt, and no FMA contraction (the host never contracts, so a contracted
/// a * b + c moves bits). `--device-int128` because NVRTC refuses `__int128` without it on every
/// arch (runtime/hypot64.cu's exact products).
pub(crate) const FLAGS: [&std::ffi::CStr; 5] = [
    c"-ftz=false",
    c"-prec-div=true",
    c"-prec-sqrt=true",
    c"-fmad=false",
    c"--device-int128",
];

/// `m` compiled for `arch` with `flags` (the runtime passes [`FLAGS`]) into a cubin.
pub(crate) fn compile(
    f: &libs::Nvrtc,
    m: &Module,
    arch: (i32, i32),
    flags: &[&std::ffi::CStr],
) -> Result<Vec<u8>> {
    let src = CString::new(m.source).map_err(|e| rt("source", e))?;
    let name = CString::new(m.name).map_err(|e| rt("name", e))?;
    let opt = CString::new(format!("--gpu-architecture=sm_{}{}", arch.0, arch.1))
        .map_err(|e| rt("option", e))?;
    let mut opts = vec![opt.as_ptr()];
    opts.extend(flags.iter().map(|m| m.as_ptr()));
    let mut prog: libs::NvrtcProgram = std::ptr::null_mut();
    let null = std::ptr::null();
    // SAFETY: every pointer outlives its call; `prog` is live until `destroy` below.
    unsafe {
        libs::check(
            "nvrtcCreateProgram",
            (f.create)(&mut prog, src.as_ptr(), name.as_ptr(), 0, null, null),
        )?;
        let status = (f.compile)(prog, opts.len() as i32, opts.as_ptr());
        if status != 0 {
            let mut n = 0usize;
            let mut log = Vec::new();
            if (f.log_size)(prog, &mut n) == 0 {
                log = vec![0u8; n];
                (f.log)(prog, log.as_mut_ptr().cast::<c_char>());
            }
            (f.destroy)(&mut prog);
            let log = String::from_utf8_lossy(&log);
            return Err(rt(&format!("compile {} ({log})", m.name), status));
        }
        let mut n = 0usize;
        libs::check("nvrtcGetCUBINSize", (f.cubin_size)(prog, &mut n))?;
        let mut bin = vec![0u8; n];
        libs::check("nvrtcGetCUBIN", (f.cubin)(prog, bin.as_mut_ptr().cast()))?;
        libs::check("nvrtcDestroyProgram", (f.destroy)(&mut prog))?;
        Ok(bin)
    }
}

fn device(m: &'static Module, ordinal: i32) -> Result<&'static Device> {
    let mut map = devices()
        .lock()
        .map_err(|_| rt("device cache", "poisoned"))?;
    if let Some(d) = map.get(&(m.name, ordinal)) {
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
    let bin = cubin_cache::cubin(f, m, arch, &FLAGS)?;
    let _cur = Current::push(ctx as usize)?;
    // SAFETY: the cubin is a complete image and the context is current.
    let module =
        unsafe { drv::module::load_data(bin.as_ptr().cast()) }.map_err(|e| rt("load", e))?;
    let (mut funcs, mut widths) = (HashMap::new(), HashMap::new());
    for &name in m.kernels {
        let c = CString::new(name).map_err(|e| rt("name", e))?;
        // SAFETY: `module` was loaded above and is never unloaded.
        let f = unsafe { drv::module::get_function(module, c) }.map_err(|e| rt(name, e))?;
        funcs.insert(name, f as usize);
        let w = params::widths(f, name, m.source).map_err(|e| e.to_string());
        widths.insert(name, w);
    }
    let d: &'static Device = Box::leak(Box::new(Device {
        ctx: ctx as usize,
        funcs,
        widths,
        arch,
    }));
    map.insert((m.name, ordinal), d);
    Ok(d)
}

/// `ordinal`'s primary context made current with no module loaded: for library calls (cuFFT plan
/// sizing) made outside a launch. The context is retained once per device for the process.
pub fn primary(ordinal: i32) -> Result<Current> {
    static CTX: OnceLock<Mutex<HashMap<i32, usize>>> = OnceLock::new();
    let mut map = (CTX.get_or_init(|| Mutex::new(HashMap::new())).lock())
        .map_err(|_| rt("context cache", "poisoned"))?;
    if let Some(&c) = map.get(&ordinal) {
        return Current::push(c);
    }
    require_libraries()?;
    drv::init().map_err(|e| rt("cuInit", e))?;
    let dev = drv::device::get(ordinal).map_err(|e| rt("cuDeviceGet", e))?;
    // SAFETY: `dev` came from `device::get`; the primary context is retained for the process.
    let ctx = unsafe { drv::primary_ctx::retain(dev) }.map_err(|e| rt("primary context", e))?;
    map.insert(ordinal, ctx as usize);
    Current::push(ctx as usize)
}

/// The device's primary context made current for one call, the caller's restored on drop.
pub struct Current;

impl Current {
    pub fn push(ctx: usize) -> Result<Self> {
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

/// A launch context: one module on one device, its pushed context and torch's stream.
pub struct Launch {
    dev: &'static Device,
    stream: u64,
    lease: std::cell::Cell<Option<staging::Lease>>,
    _cur: Current,
}

impl Drop for Launch {
    fn drop(&mut self) {
        staging::release(self.dev.ctx, self.stream, self.lease.get());
    }
}

impl Launch {
    pub fn new(m: &'static Module, ordinal: i32, stream: u64) -> Result<Self> {
        let dev = device(m, ordinal)?;
        Ok(Launch {
            dev,
            stream,
            lease: std::cell::Cell::new(None),
            _cur: Current::push(dev.ctx)?,
        })
    }

    pub fn arch(&self) -> (i32, i32) {
        self.dev.arch
    }

    pub fn stream(&self) -> u64 {
        self.stream
    }

    fn cu_stream(&self) -> sys::CUstream {
        self.stream as usize as sys::CUstream
    }

    /// Enqueue `name` on the stream over a `(blocks_x, blocks_y)` grid of `block` threads.
    pub fn run(&self, name: &str, blocks: (u32, u32), block: u32, args: &mut [Arg]) -> Result<()> {
        let f = *self
            .dev
            .funcs
            .get(name)
            .ok_or_else(|| rt(name, "unknown kernel"))?;
        if let Some((i, Arg::Over(v))) = args
            .iter()
            .enumerate()
            .find(|(_, a)| matches!(a, Arg::Over(_)))
        {
            return Err(Error::Value(format!(
                "{name}: argument {i} = {v} exceeds a 32-bit kernel argument"
            )));
        }
        let want = match self.dev.widths.get(name) {
            Some(Ok(w)) => w,
            Some(Err(e)) => return Err(Error::Runtime(e.clone())),
            None => return Err(rt(name, "no parameter widths")),
        };
        let given: Vec<usize> = args
            .iter()
            .map(|a| match a {
                Arg::P(_) | Arg::L(_) | Arg::D(_) => 8,
                Arg::U(_) | Arg::F(_) | Arg::Over(_) => 4,
            })
            .collect();
        params::check(name, want, &given)?;
        let mut ptrs: Vec<*mut c_void> = args
            .iter_mut()
            .map(|a| match a {
                Arg::P(v) | Arg::L(v) | Arg::Over(v) => std::ptr::from_mut(v).cast(),
                Arg::U(v) => std::ptr::from_mut(v).cast(),
                Arg::D(v) => std::ptr::from_mut(v).cast(),
                Arg::F(v) => std::ptr::from_mut(v).cast(),
            })
            .collect();
        // SAFETY: the arguments' count and widths match the function's; the caller vouches for
        // every pointer.
        unsafe {
            drv::launch_kernel(
                f as sys::CUfunction,
                (blocks.0.max(1), blocks.1.max(1), 1),
                (block, 1, 1),
                0,
                self.cu_stream(),
                &mut ptrs,
            )
        }
        .map_err(|e| rt(name, e))
    }

    /// Zero `bytes` at `ptr`, ordered on the stream.
    pub fn zero(&self, ptr: u64, bytes: usize) -> Result<()> {
        // SAFETY: the caller vouches for the extent.
        unsafe { drv::memset_d8_async(ptr, 0, bytes, self.cu_stream()) }
            .map_err(|e| rt("memset", e))
    }

    /// Copy `bytes` device to device, ordered on the stream.
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        // SAFETY: the caller vouches for both extents.
        unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.cu_stream()) }
            .result()
            .map_err(|e| rt("cuMemcpyDtoDAsync", e))
    }

    /// Read `n` values at `src` back to the host, waiting for the stream to reach them.
    pub fn read<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let bytes = std::mem::size_of_val(v.as_slice());
        // SAFETY: `v` holds `bytes`; the caller vouches for the device extent.
        unsafe { sys::cuMemcpyDtoHAsync_v2(v.as_mut_ptr().cast(), src, bytes, self.cu_stream()) }
            .result()
            .map_err(|e| rt("cuMemcpyDtoHAsync", e))?;
        // SAFETY: a plain wait on the stream the copy was enqueued on.
        unsafe { sys::cuStreamSynchronize(self.cu_stream()) }
            .result()
            .map_err(|e| rt("cuStreamSynchronize", e))?;
        Ok(v)
    }

    /// The `ec-profile` diagnostic build only: wait for the stream, then copy `dst.len()` values
    /// from `src` to the host. A host sync, so never on a production path.
    #[cfg(feature = "ec-profile")]
    pub fn download<T: Copy>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        // SAFETY: the stream handle is live; the caller vouches for `src`'s extent.
        unsafe { sys::cuStreamSynchronize(self.cu_stream()) }
            .result()
            .map_err(|e| rt("cuStreamSynchronize", e))?;
        // SAFETY: `dst` is a live, writable slice of plain-data values.
        unsafe { sys::cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), src, std::mem::size_of_val(dst)) }
            .result()
            .map_err(|e| rt("cuMemcpyDtoH", e))
    }

    /// Upload a host table to `dst`, ordered on the stream. The bytes go through this call's
    /// pinned staging slot ([`staging`]), so the copy is truly asynchronous; without the pinned
    /// allocator they are copied from pageable memory, which waits for the stream to drain.
    pub fn upload<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(src);
        // SAFETY: a live slice of plain-data values, viewed as its bytes.
        let raw = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), bytes) };
        let mut lease = self.lease.get();
        let staged = staging::upload(self.dev.ctx, self.stream, &mut lease, dst, raw)?;
        self.lease.set(lease);
        if staged {
            return Ok(());
        }
        // SAFETY: `src` is live for the call; the caller vouches for `dst`'s extent.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr().cast(), bytes, self.cu_stream()) }
            .result()
            .map_err(|e| rt("cuMemcpyHtoDAsync", e))
    }
}

/// The current context and the device's primary context of `m`, as integers (interop evidence).
pub fn contexts(m: &'static Module, ordinal: i32) -> Result<(u64, u64)> {
    let dev = device(m, ordinal)?;
    let cur = drv::ctx::get_current().map_err(|e| rt("cuCtxGetCurrent", e))?;
    Ok((cur.map_or(0, |c| c as u64), dev.ctx as u64))
}
