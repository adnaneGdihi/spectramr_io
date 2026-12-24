//! The CUDA driver, through cudarc's run-time loader.

use super::driver::{Call, Driver, Fault, Fft, Widths};
use super::rt::{FLAGS, Module};
use super::{cubin_cache, cublas, libs, params};
use crate::core::error::{Error, Result};
use cudarc::driver::sys::{self, CUdevice_attribute::*};
use cudarc::driver::{DriverError, result as drv};
use std::ffi::{CString, c_void};

pub struct Cuda;

impl From<DriverError> for Fault {
    fn from(e: DriverError) -> Fault {
        Fault {
            debug: format!("{e:?}"),
            text: e.to_string(),
        }
    }
}

fn stream(s: u64) -> sys::CUstream {
    s as usize as sys::CUstream
}

// SAFETY of the blocks below: each passes its arguments through under the trait's contract, and
// writes only through references to locals.
impl Driver for Cuda {
    fn name(&self) -> &'static str {
        "CUDA"
    }

    fn require(&self) -> Result<()> {
        // SAFETY: probing loads the driver library by name and calls nothing in it.
        if !unsafe { sys::is_culib_present() } {
            return Err(Error::Runtime(
                "CUDA: the CUDA driver library (libcuda) is not loadable".into(),
            ));
        }
        libs::get().map(|_| ())
    }

    fn compile(&self, m: &Module, arch: (i32, i32)) -> Result<Vec<u8>> {
        cubin_cache::cubin(libs::get()?, m, arch, &FLAGS)
    }

    fn fft(&self) -> Result<&dyn Fft> {
        libs::get().map(|l| l as &dyn Fft)
    }

    fn blas(&self) -> Result<&cublas::Cublas> {
        cublas::get()
    }

    fn init(&self) -> Call<()> {
        Ok(drv::init()?)
    }

    fn device(&self, ordinal: i32) -> Call<i32> {
        Ok(drv::device::get(ordinal)?)
    }

    fn arch(&self, dev: i32) -> Call<(i32, i32)> {
        let of = |a| unsafe { drv::device::get_attribute(dev, a) };
        Ok((
            of(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            of(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    fn total_memory(&self, dev: i32) -> Call<usize> {
        Ok(unsafe { drv::device::total_mem(dev) }?)
    }

    fn retain_primary(&self, dev: i32) -> Call<usize> {
        Ok(unsafe { drv::primary_ctx::retain(dev) }? as usize)
    }

    unsafe fn push_context(&self, ctx: usize) -> Call<()> {
        Ok(unsafe { sys::cuCtxPushCurrent_v2(ctx as sys::CUcontext) }.result()?)
    }

    fn pop_context(&self) {
        let mut old = std::ptr::null_mut();
        let _ = unsafe { sys::cuCtxPopCurrent_v2(&mut old) };
    }

    fn current_context(&self) -> Call<usize> {
        Ok(drv::ctx::get_current()?.map_or(0, |c| c as usize))
    }

    fn context_device(&self) -> Call<i32> {
        let mut dev = -1;
        unsafe { sys::cuCtxGetDevice(&mut dev) }.result()?;
        Ok(dev)
    }

    unsafe fn load(&self, image: &[u8]) -> Call<usize> {
        Ok(unsafe { drv::module::load_data(image.as_ptr().cast()) }? as usize)
    }

    unsafe fn function(&self, module: usize, name: &str) -> Call<usize> {
        let c = CString::new(name).map_err(|e| Fault {
            debug: format!("{e:?}"),
            text: e.to_string(),
        })?;
        Ok(unsafe { drv::module::get_function(module as sys::CUmodule, c) }? as usize)
    }

    unsafe fn widths(&self, m: &Module, _module: usize, funcs: &[usize]) -> Vec<Widths> {
        let one = |(&f, name): (&usize, &&str)| {
            params::widths(f as sys::CUfunction, name, m.source).map_err(|e| e.to_string())
        };
        funcs.iter().zip(m.kernels).map(one).collect()
    }

    unsafe fn launch(
        &self,
        f: usize,
        blocks: (u32, u32),
        block: u32,
        s: u64,
        args: &mut [*mut c_void],
    ) -> Call<()> {
        let (grid, one) = ((blocks.0, blocks.1, 1), (block, 1, 1));
        let f = f as sys::CUfunction;
        Ok(unsafe { drv::launch_kernel(f, grid, one, 0, stream(s), args) }?)
    }

    unsafe fn zero(&self, ptr: u64, bytes: usize, s: u64) -> Call<()> {
        Ok(unsafe { drv::memset_d8_async(ptr, 0, bytes, stream(s)) }?)
    }

    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize, s: u64) -> Call<()> {
        Ok(unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream(s)) }.result()?)
    }

    unsafe fn copy_to_host(&self, dst: *mut c_void, src: u64, n: usize, s: u64) -> Call<()> {
        Ok(unsafe { sys::cuMemcpyDtoHAsync_v2(dst, src, n, stream(s)) }.result()?)
    }

    unsafe fn copy_to_device(&self, dst: u64, src: *const c_void, n: usize, s: u64) -> Call<()> {
        Ok(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, n, stream(s)) }.result()?)
    }

    unsafe fn synchronize(&self, s: u64) -> Call<()> {
        Ok(unsafe { sys::cuStreamSynchronize(stream(s)) }.result()?)
    }

    fn event(&self) -> Call<usize> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        unsafe { sys::cuEventCreate(&mut ev, flags) }.result()?;
        Ok(ev as usize)
    }

    unsafe fn record(&self, event: usize, s: u64) -> Call<()> {
        Ok(unsafe { sys::cuEventRecord(event as sys::CUevent, stream(s)) }.result()?)
    }

    unsafe fn event_done(&self, event: usize) -> Call<bool> {
        match unsafe { sys::cuEventQuery(event as sys::CUevent) } {
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            r => Ok(r.result().map(|()| true)?),
        }
    }

    unsafe fn event_wait(&self, event: usize) -> Call<()> {
        Ok(unsafe { sys::cuEventSynchronize(event as sys::CUevent) }.result()?)
    }

    fn pointer_device(&self, ptr: u64) -> Call<i32> {
        let mut ord = -1i32;
        let attr = sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL;
        unsafe { sys::cuPointerGetAttribute(std::ptr::from_mut(&mut ord).cast(), attr, ptr) }
            .result()?;
        Ok(ord)
    }

    fn allocation(&self, ptr: u64) -> Call<(u64, usize)> {
        let (mut base, mut size) = (0u64, 0usize);
        unsafe { sys::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) }.result()?;
        Ok((base, size))
    }

    #[cfg(test)]
    fn allocate(&self, bytes: usize) -> Call<u64> {
        Ok(unsafe { drv::malloc_sync(bytes) }?)
    }
}
