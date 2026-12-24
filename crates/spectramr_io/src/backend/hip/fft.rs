//! hipFFT behind the plans: cuFFT's calls under other names, with a pointer for a handle.

use super::{fail, library, sym};
use crate::backend::cuda::runtime::driver::Fft;
use crate::backend::cuda::runtime::libs::{CUFFT_C2C, CUFFT_Z2Z};
use crate::core::error::Result;
use libloading::Library;
use std::ffi::{c_int, c_void};
use std::path::Path;

type Plan = *mut c_void;
type Ints = *mut c_int;
type MakeMany = unsafe extern "C" fn(
    Plan,
    c_int,
    Ints,
    Ints,
    c_int,
    c_int,
    Ints,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut usize,
) -> c_int;
type SetPtr = unsafe extern "C" fn(Plan, *mut c_void) -> c_int;
type Exec = unsafe extern "C" fn(Plan, *mut c_void, *mut c_void, c_int) -> c_int;

pub(super) struct HipFft {
    create: unsafe extern "C" fn(*mut Plan) -> c_int,
    set_auto: unsafe extern "C" fn(Plan, c_int) -> c_int,
    make: MakeMany,
    set_work: SetPtr,
    set_stream: SetPtr,
    c2c: Exec,
    z2z: Exec,
    destroy: unsafe extern "C" fn(Plan) -> c_int,
    _lib: Library,
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(fail(format!("{what} failed with status {status}")))
}

impl HipFft {
    pub(super) fn open(path: &Path) -> Result<HipFft> {
        let lib = library(path)?;
        Ok(HipFft {
            create: sym(&lib, "hipfftCreate")?,
            set_auto: sym(&lib, "hipfftSetAutoAllocation")?,
            make: sym(&lib, "hipfftMakePlanMany")?,
            set_work: sym(&lib, "hipfftSetWorkArea")?,
            set_stream: sym(&lib, "hipfftSetStream")?,
            c2c: sym(&lib, "hipfftExecC2C")?,
            z2z: sym(&lib, "hipfftExecZ2Z")?,
            destroy: sym(&lib, "hipfftDestroy")?,
            _lib: lib,
        })
    }
}

impl Fft for HipFft {
    fn make(&self, dims: &[i32], batch: i32, double: bool) -> Result<(usize, usize)> {
        let mut n = dims.to_vec();
        let null = std::ptr::null_mut();
        // hipFFT gives its transform types cuFFT's values.
        let kind = if double { CUFFT_Z2Z } else { CUFFT_C2C };
        let (mut p, mut work) = (std::ptr::null_mut(), 0usize);
        // SAFETY: `n`, `p` and `work` outlive the calls; null embeds select the contiguous layout.
        unsafe {
            check("hipfftCreate", (self.create)(&mut p))?;
            check("hipfftSetAutoAllocation", (self.set_auto)(p, 0))?;
            let (rank, n) = (dims.len() as i32, n.as_mut_ptr());
            let made = (self.make)(p, rank, n, null, 1, 0, null, 1, 0, kind, batch, &mut work);
            check("hipfftMakePlanMany", made)?;
        }
        Ok((p as usize, work))
    }

    unsafe fn exec(
        &self,
        plan: usize,
        stream: u64,
        work: u64,
        (src, dst): (u64, u64),
        (inverse, double): (bool, bool),
    ) -> Result<()> {
        let plan = plan as Plan;
        let dir = if inverse { 1 } else { -1 };
        let p = |v: u64| v as usize as *mut c_void;
        let run = if double { self.z2z } else { self.c2c };
        // SAFETY: the trait's contract.
        unsafe {
            check("hipfftSetStream", (self.set_stream)(plan, p(stream)))?;
            check("hipfftSetWorkArea", (self.set_work)(plan, p(work)))?;
            check("hipfftExec", run(plan, p(src), p(dst), dir))
        }
    }

    unsafe fn destroy(&self, plan: usize) {
        // SAFETY: the trait's contract.
        let _ = unsafe { (self.destroy)(plan as Plan) };
    }
}
