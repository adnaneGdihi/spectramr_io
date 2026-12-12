//! A caller's raw device address checked against the driver's record of its allocation before
//! any kernel reads it: the bindings take integers, not tensors.

use crate::backend::cuda::runtime::rt::{Launch, rt};
use crate::core::error::{Error, Result};
use cudarc::driver::sys;

impl Launch {
    /// `bytes` at `ptr` lie inside one allocation on this launch's device; `what` names the
    /// buffer. A caller's raw address is checked here before any kernel reads it.
    pub fn check_extent(&self, ptr: u64, bytes: usize, what: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let bad = |why: String| Error::Value(format!("{what}: {why}"));
        let mut ord: i32 = -1;
        let attr = sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL;
        // SAFETY: writes one int; an address the driver does not know returns an error.
        let r =
            unsafe { sys::cuPointerGetAttribute(std::ptr::from_mut(&mut ord).cast(), attr, ptr) };
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(bad(format!("{ptr:#x} is not device memory ({r:?})")));
        }
        let mut dev: i32 = -1;
        // SAFETY: writes one int; this launch's context is current.
        unsafe { sys::cuCtxGetDevice(&mut dev) }
            .result()
            .map_err(|e| rt("cuCtxGetDevice", e))?;
        if ord != dev {
            return Err(bad(format!(
                "on device {ord}, the call runs on device {dev}"
            )));
        }
        let (mut base, mut size) = (0u64, 0usize);
        // SAFETY: writes the allocation's base and size.
        unsafe { sys::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) }
            .result()
            .map_err(|e| bad(format!("no allocation holds {ptr:#x} ({e:?})")))?;
        let end = (ptr - base) as usize + bytes;
        if end > size {
            return Err(bad(format!(
                "{bytes} bytes from {ptr:#x} overrun its allocation of {size} bytes at {base:#x}"
            )));
        }
        Ok(())
    }
}
