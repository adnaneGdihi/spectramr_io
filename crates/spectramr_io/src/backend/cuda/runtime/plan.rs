//! Batched 1-, 2- and 3-D complex64 and complex128 cuFFT plans whose work area the caller owns:
//! made once per device, grid, batch and precision with auto-allocation off, so a transform allocates nothing; each
//! execution is handed a slice of torch's workspace tensor. The one plan cache of the crate.

use crate::backend::cuda::runtime::libs::{self, CUFFT_C2C, CUFFT_Z2Z};
use crate::backend::cuda::runtime::rt::{Launch, primary, rt};
use crate::core::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// The element type of a transform: `cufftExecC2C` or `cufftExecZ2Z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    C64,
    C128,
}

/// `(ordinal, grid dims padded with 0, batch, precision)`.
type PlanKey = (i32, [usize; 3], usize, Precision);

fn plans() -> &'static Mutex<HashMap<PlanKey, (i32, usize)>> {
    static P: OnceLock<Mutex<HashMap<PlanKey, (i32, usize)>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The plan of `batch` contiguous grids of `key.1`'s non-zero dims and its work-area bytes, made
/// on first use (the device's context must be current).
fn plan_of(map: &mut HashMap<PlanKey, (i32, usize)>, key: PlanKey) -> Result<(i32, usize)> {
    if let Some(&p) = map.get(&key) {
        return Ok(p);
    }
    let (_, dims, batch, precision) = key;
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
                match precision {
                    Precision::C64 => CUFFT_C2C,
                    Precision::C128 => CUFFT_Z2Z,
                },
                batch as i32,
                &mut work,
            ),
        )?;
    }
    map.insert(key, (handle, work));
    Ok((handle, work))
}

/// `dims` (1 to 3 of them, outermost first) as a cache key.
fn key(ordinal: i32, dims: &[usize], batch: usize, precision: Precision) -> Result<PlanKey> {
    if dims.is_empty() || dims.len() > 3 || dims.contains(&0) {
        return Err(Error::Value(format!(
            "a cuFFT grid takes 1 to 3 positive dims, got {dims:?}"
        )));
    }
    let mut d = [0usize; 3];
    d[..dims.len()].copy_from_slice(dims);
    Ok((ordinal, d, batch, precision))
}

/// Work-area bytes the transform of `batch` grids of `dims` needs on `l`'s device.
pub fn work_bytes_n(_l: &Launch, ordinal: i32, dims: &[usize], batch: usize) -> Result<usize> {
    work_bytes_at(ordinal, dims, batch, Precision::C64)
}

/// Work-area bytes of the `precision` transform of `batch` grids of `dims` on device `ordinal`,
/// with no launch: the device's primary context is made current for the plan.
pub fn work_bytes_at(
    ordinal: i32,
    dims: &[usize],
    batch: usize,
    precision: Precision,
) -> Result<usize> {
    let k = key(ordinal, dims, batch, precision)?;
    let _cur = primary(ordinal)?;
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    plan_of(&mut map, k).map(|p| p.1)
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
    fftn_of(
        l,
        ordinal,
        dims,
        batch,
        (src, dst),
        work,
        (inverse, Precision::C64),
    )
}

/// [`fftn`] of `precision` grids.
pub fn fftn_of(
    l: &Launch,
    ordinal: i32,
    dims: &[usize],
    batch: usize,
    (src, dst): (u64, u64),
    work: (u64, usize),
    (inverse, precision): (bool, Precision),
) -> Result<()> {
    let f = libs::get()?;
    let k = key(ordinal, dims, batch, precision)?;
    let mut map = plans().lock().map_err(|_| rt("cuFFT cache", "poisoned"))?;
    let (plan, need) = plan_of(&mut map, k)?;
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
        if precision == Precision::C128 {
            libs::check("cufftExecZ2Z", (f.exec_z2z)(plan, p(src), p(dst), dir))
        } else {
            libs::check("cufftExecC2C", (f.exec_c2c)(plan, p(src), p(dst), dir))
        }
    }
}
