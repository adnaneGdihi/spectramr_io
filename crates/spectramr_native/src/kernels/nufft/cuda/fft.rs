//! The grid DFT through the cuFFT `libs::init` opened, plans cached per device, grid and batch.

use super::super::super::super::core::error::Result;
use super::libs::{self, CUFFT_C2C};
use super::{Launch, rt};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

type PlanKey = (i32, usize, usize, usize);

fn fft_plans() -> &'static Mutex<HashMap<PlanKey, i32>> {
    static P: OnceLock<Mutex<HashMap<PlanKey, i32>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The unnormalised 2-D DFT of `items` grids in place on the stream (`inverse`: `e^{+i}`).
pub fn fft_grids(
    l: &Launch,
    ordinal: i32,
    grid: u64,
    (k0, k1): (usize, usize),
    items: usize,
    inverse: bool,
) -> Result<()> {
    let f = libs::get()?;
    let mut plans = fft_plans()
        .lock()
        .map_err(|_| rt("cuFFT cache", "poisoned"))?;
    let key = (ordinal, k0, k1, items);
    let plan = match plans.get(&key) {
        Some(&h) => h,
        None => {
            let mut n = [k0 as i32, k1 as i32];
            let null = std::ptr::null_mut();
            let mut h = 0;
            // SAFETY: `n` and `h` outlive the call; null embeds select the contiguous layout.
            let s = unsafe {
                (f.plan_many)(
                    &mut h,
                    2,
                    n.as_mut_ptr(),
                    null,
                    1,
                    0,
                    null,
                    1,
                    0,
                    CUFFT_C2C,
                    items as i32,
                )
            };
            libs::check("cufftPlanMany", s)?;
            plans.insert(key, h);
            h
        }
    };
    let dir = if inverse { 1 } else { -1 };
    let g = grid as usize as *mut std::ffi::c_void;
    // SAFETY: live plan, caller-vouched grids; the held lock serialises set_stream and exec.
    unsafe {
        libs::check(
            "cufftSetStream",
            (f.set_stream)(plan, l.stream() as usize as *mut std::ffi::c_void),
        )?;
        libs::check("cufftExecC2C", (f.exec_c2c)(plan, g, g, dir))
    }
}
