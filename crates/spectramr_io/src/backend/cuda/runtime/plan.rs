//! Batched 1-, 2- and 3-D complex64 and complex128 cuFFT plans whose work area the caller owns: made once per
//! device, grid and batch with auto-allocation off, so a transform allocates nothing; each
//! execution is handed a slice of torch's workspace tensor. The one plan cache of the crate.

use crate::backend::cuda::runtime::libs::{self, CUFFT_C2C, CUFFT_Z2Z};
use crate::backend::cuda::runtime::rt::{Launch, rt};
use crate::core::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// `(ordinal, grid dims padded with 0, batch, complex128)`.
type PlanKey = (i32, [usize; 3], usize, bool);

fn plans() -> &'static Mutex<HashMap<PlanKey, (i32, usize)>> {
    static P: OnceLock<Mutex<HashMap<PlanKey, (i32, usize)>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The plan of `batch` contiguous grids of `key.1`'s non-zero dims and its work-area bytes, made
/// on first use (the device's context must be current: `l` holds it).
fn plan_of(
    _l: &Launch,
    map: &mut HashMap<PlanKey, (i32, usize)>,
    key: PlanKey,
) -> Result<(i32, usize)> {
    if let Some(&p) = map.get(&key) {
        return Ok(p);
    }
    let (_, dims, batch, double) = key;
    let rank = dims.iter().take_while(|&&d| d > 0).count();
    let grid: usize = dims[..rank].iter().product();
    let too_big = |v: usize| i32::try_from(v).is_err();
    if rank == 0 || dims[..rank].iter().any(|&d| too_big(d)) || too_big(batch) || too_big(grid) {
        return Err(Error::Unsupported(format!(
            "cuFFT plan of {batch} grids of {:?} exceeds 32-bit sizes",
            &dims[..rank]
        )));
    }
    let f = libs::get()?;
    let mut n = [dims[0] as i32, dims[1] as i32, dims[2] as i32];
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
                rank as i32,
                n.as_mut_ptr(),
                null,
                1,
                0,
                null,
                1,
                0,
                if double { CUFFT_Z2Z } else { CUFFT_C2C },
                batch as i32,
                &mut work,
            ),
        )?;
    }
    map.insert(key, (handle, work));
    Ok((handle, work))
}

/// `dims` (1 to 3 of them, outermost first) as a cache key.
fn key(ordinal: i32, dims: &[usize], batch: usize, double: bool) -> Result<PlanKey> {
    if dims.is_empty() || dims.len() > 3 || dims.contains(&0) {
        return Err(Error::Value(format!(
            "a cuFFT grid takes 1 to 3 positive dims, got {dims:?}"
        )));
    }
    let mut d = [0usize; 3];
    d[..dims.len()].copy_from_slice(dims);
    Ok((ordinal, d, batch, double))
}

/// Work-area bytes the transform of `batch` grids of `dims` needs on `l`'s device.
pub fn work_bytes_n(l: &Launch, ordinal: i32, dims: &[usize], batch: usize) -> Result<usize> {
    work_bytes_of(l, ordinal, dims, batch, false)
}

/// [`work_bytes_n`] of a complex64 (`double` false) or complex128 transform.
pub fn work_bytes_of(
    l: &Launch,
    ordinal: i32,
    dims: &[usize],
    batch: usize,
    double: bool,
) -> Result<usize> {
    let k = key(ordinal, dims, batch, double)?;
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    plan_of(l, &mut map, k).map(|p| p.1)
}

/// Work-area bytes the transform of `batch` `(h, w)` grids needs on `l`'s device.
pub fn work_bytes(l: &Launch, ordinal: i32, h: usize, w: usize, batch: usize) -> Result<usize> {
    work_bytes_n(l, ordinal, &[h, w], batch)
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
    fftn(l, ordinal, &[h, w], batch, (src, dst), work, inverse)
}

/// The unnormalised DFT over `dims` (1 to 3, outermost first) of `batch` contiguous grids from
/// `io.0` into `io.1` (equal for in place), with `work` (at least [`work_bytes_n`]).
pub fn fftn(
    l: &Launch,
    ordinal: i32,
    dims: &[usize],
    batch: usize,
    (src, dst): (u64, u64),
    work: (u64, usize),
    inverse: bool,
) -> Result<()> {
    fftn_of(l, ordinal, dims, batch, (src, dst), work, (inverse, false))
}

/// [`fftn`] of complex64 (`dir.1` false) or complex128 grids; `dir.0` is `inverse`.
pub fn fftn_of(
    l: &Launch,
    ordinal: i32,
    dims: &[usize],
    batch: usize,
    (src, dst): (u64, u64),
    work: (u64, usize),
    (inverse, double): (bool, bool),
) -> Result<()> {
    let f = libs::get()?;
    let k = key(ordinal, dims, batch, double)?;
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    let (plan, need) = plan_of(l, &mut map, k)?;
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
        if double {
            libs::check("cufftExecZ2Z", (f.exec_z2z)(plan, p(src), p(dst), dir))
        } else {
            libs::check("cufftExecC2C", (f.exec_c2c)(plan, p(src), p(dst), dir))
        }
    }
}
