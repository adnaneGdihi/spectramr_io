//! A caller's raw device address checked against the driver's record of its allocation before
//! any kernel reads it: the bindings take integers, not tensors.

use crate::backend::cuda::runtime::driver::driver;
use crate::backend::cuda::runtime::rt::{Launch, rt};
use crate::core::error::{Error, Result};

impl Launch {
    /// `bytes` at `ptr` lie inside one allocation on this launch's device; `what` names the
    /// buffer. A caller's raw address is checked here before any kernel reads it.
    pub fn check_extent(&self, ptr: u64, bytes: usize, what: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let bad = |why: String| Error::Value(format!("{what}: {why}"));
        let d = driver();
        let ord = d.pointer_device(ptr);
        let ord = ord.map_err(|e| bad(format!("{ptr:#x} is not device memory ({e:?})")))?;
        let dev = d.context_device().map_err(|e| rt("cuCtxGetDevice", e))?;
        if ord != dev {
            return Err(bad(format!(
                "on device {ord}, the call runs on device {dev}"
            )));
        }
        let (base, size) = d
            .allocation(ptr)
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
