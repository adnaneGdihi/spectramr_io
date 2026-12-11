//! Batched 2-D complex64 cuFFT plans whose work area the caller owns: made once per device, grid
//! and batch with auto-allocation off, so a transform allocates nothing; each execution is handed
//! a slice of torch's workspace tensor.

use super::super::super::core::error::{Error, Result};
use super::libs::{self, CUFFT_C2C};
use super::rt::{Launch, rt};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

type PlanKey = (i32, usize, usize, usize);

fn plans() -> &'static Mutex<HashMap<PlanKey, (i32, usize)>> {
    static P: OnceLock<Mutex<HashMap<PlanKey, (i32, usize)>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The plan of `batch` contiguous `(h, w)` grids and its work-area bytes, made on first use (the
/// device's context must be current: `l` holds it).
fn plan_of(
    _l: &Launch,
    map: &mut HashMap<PlanKey, (i32, usize)>,
    key: PlanKey,
) -> Result<(i32, usize)> {
    if let Some(&p) = map.get(&key) {
        return Ok(p);
    }
    let (_, h, w, batch) = key;
    let too_big = |v: usize| i32::try_from(v).is_err();
    if too_big(h) || too_big(w) || too_big(batch) || too_big(h * w) {
        return Err(Error::Unsupported(format!(
            "cuFFT plan of {batch} grids of ({h}, {w}) exceeds 32-bit sizes"
        )));
    }
    let f = libs::get()?;
    let mut n = [h as i32, w as i32];
    let null = std::ptr::null_mut();
    let (mut handle, mut work) = (0, 0usize);
    // SAFETY: `n`, `handle` and `work` outlive the calls; null embeds select the contiguous layout.
    unsafe {
        libs::check("cufftCreate", (f.plan_create)(&mut handle))?;
        libs::check("cufftSetAutoAllocation", (f.set_auto_allocation)(handle, 0))?;
        libs::check(
            "cufftMakePlanMany",
            (f.make_plan_many)(
                handle,
                2,
                n.as_mut_ptr(),
                null,
                1,
                0,
                null,
                1,
                0,
                CUFFT_C2C,
                batch as i32,
                &mut work,
            ),
        )?;
    }
    map.insert(key, (handle, work));
    Ok((handle, work))
}

/// Work-area bytes the transform of `batch` `(h, w)` grids needs on `l`'s device.
pub fn work_bytes(l: &Launch, ordinal: i32, h: usize, w: usize, batch: usize) -> Result<usize> {
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    plan_of(l, &mut map, (ordinal, h, w, batch)).map(|p| p.1)
}

/// The unnormalised 2-D DFT (`inverse`: `e^{+i}`) of `batch` grids from `src` into `dst` (equal
/// for in place) on the stream, with `work` (at least [`work_bytes`]) as the work area.
#[allow(clippy::too_many_arguments)]
pub fn fft2(
    l: &Launch,
    ordinal: i32,
    (h, w): (usize, usize),
    batch: usize,
    src: u64,
    dst: u64,
    work: (u64, usize),
    inverse: bool,
) -> Result<()> {
    let f = libs::get()?;
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    let (plan, need) = plan_of(l, &mut map, (ordinal, h, w, batch))?;
    if work.1 < need {
        return Err(Error::Value(format!(
            "cuFFT work area of {} bytes, the plan needs {need}",
            work.1
        )));
    }
    let dir = if inverse { 1 } else { -1 };
    let p = |v: u64| v as usize as *mut c_void;
    // SAFETY: live plan, caller-vouched buffers; the held lock serialises the plan's state.
    unsafe {
        libs::check("cufftSetStream", (f.set_stream)(plan, p(l.stream())))?;
        libs::check("cufftSetWorkArea", (f.set_work_area)(plan, p(work.0)))?;
        libs::check("cufftExecC2C", (f.exec_c2c)(plan, p(src), p(dst), dir))
    }
}
