//! The grid DFT through cuFFT (cudarc), plans cached per device, grid and batch.

use super::super::super::super::core::error::Result;
use super::{Launch, rt};
use cudarc::cufft::{result as fft, sys as fft_sys};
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
    super::require_libraries(true)?;
    let mut plans = fft_plans()
        .lock()
        .map_err(|_| rt("cuFFT cache", "poisoned"))?;
    let key = (ordinal, k0, k1, items);
    let plan = match plans.get(&key) {
        Some(&h) => h,
        None => {
            let mut n = [k0 as i32, k1 as i32];
            let null = std::ptr::null_mut();
            // SAFETY: `n` outlives the call; null embeds select the contiguous layout.
            let h = unsafe {
                fft::plan_many(
                    2,
                    n.as_mut_ptr(),
                    null,
                    1,
                    0,
                    null,
                    1,
                    0,
                    fft_sys::cufftType::CUFFT_C2C,
                    items as i32,
                )
            }
            .map_err(|e| rt("cufftPlanMany", e))?;
            plans.insert(key, h);
            h
        }
    };
    let dir = if inverse { 1 } else { -1 };
    // SAFETY: live plan, caller-vouched grids; the held lock serialises set_stream and exec.
    unsafe {
        fft::set_stream(plan, l.stream() as usize as fft_sys::cudaStream_t)
            .map_err(|e| rt("cufftSetStream", e))?;
        let g = grid as usize as *mut fft_sys::cufftComplex;
        fft::exec_c2c(plan, g, g, dir).map_err(|e| rt("cufftExecC2C", e))
    }
}
