//! cuFFT behind the plans: auto-allocation off, contiguous grids, the caller's work area.

use super::driver::Fft;
use super::libs::{CUFFT_C2C, CUFFT_Z2Z, CufftHandle, Libs, check};
use crate::core::error::Result;
use std::ffi::c_void;

impl Fft for Libs {
    fn make(&self, dims: &[i32], batch: i32, double: bool) -> Result<(usize, usize)> {
        let mut n = dims.to_vec();
        let null = std::ptr::null_mut();
        let kind = if double { CUFFT_Z2Z } else { CUFFT_C2C };
        let (mut plan, mut work) = (0, 0usize);
        // SAFETY: `n`, `plan` and `work` outlive the calls; null embeds select the contiguous layout.
        unsafe {
            check("cufftCreate", (self.plan_create)(&mut plan))?;
            check(
                "cufftSetAutoAllocation",
                (self.set_auto_allocation)(plan, 0),
            )?;
            let (rank, n) = (dims.len() as i32, n.as_mut_ptr());
            let made = (self.make_plan_many)(
                plan, rank, n, null, 1, 0, null, 1, 0, kind, batch, &mut work,
            );
            check("cufftMakePlanMany", made)?;
        }
        Ok((plan as usize, work))
    }

    unsafe fn exec(
        &self,
        plan: usize,
        stream: u64,
        work: u64,
        (src, dst): (u64, u64),
        (inverse, double): (bool, bool),
    ) -> Result<()> {
        let plan = plan as CufftHandle;
        let dir = if inverse { 1 } else { -1 };
        let p = |v: u64| v as usize as *mut c_void;
        // SAFETY: the trait's contract.
        unsafe {
            check("cufftSetStream", (self.set_stream)(plan, p(stream)))?;
            check("cufftSetWorkArea", (self.set_work_area)(plan, p(work)))?;
            if double {
                check("cufftExecZ2Z", (self.exec_z2z)(plan, p(src), p(dst), dir))
            } else {
                check("cufftExecC2C", (self.exec_c2c)(plan, p(src), p(dst), dir))
            }
        }
    }

    unsafe fn destroy(&self, plan: usize) {
        // SAFETY: the trait's contract.
        let _ = unsafe { (self.plan_destroy)(plan as CufftHandle) };
    }
}
