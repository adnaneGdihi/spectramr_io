//! Batched 1-, 2- and 3-D complex64 and complex128 cuFFT plans whose work area the caller owns:
//! made per device, grid, batch and precision with auto-allocation off, so a transform allocates
//! nothing; each execution is handed a slice of torch's workspace tensor. The crate's cuFFT plans
//! live here, one bounded LRU per device ([`ENV`], plan_cache.rs's [`Lru`]); a plan holds only its
//! metadata and is destroyed when evicted and no longer in use.

use crate::backend::cuda::runtime::libs::{self, CUFFT_C2C, CUFFT_Z2Z};
use crate::backend::cuda::runtime::rt::{Launch, primary, rt};
use crate::core::error::{Error, Result};
use crate::transforms::device::plan_cache::Lru;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// The cuFFT plan cache's capacity per device, in plans.
pub const ENV: &str = "SPECTRAMR_IO_CUFFT_PLAN_CACHE";
/// Devices with their own cache; a higher ordinal is refused.
const DEVICES: usize = 16;
static CACHES: [Lru; DEVICES] = [const { Lru::new(ENV, "cufft_plan_cache") }; DEVICES];

/// The element type of a transform: `cufftExecC2C` or `cufftExecZ2Z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    C64,
    C128,
}

/// `(ordinal, grid dims padded with 0, batch, precision)`.
type PlanKey = (i32, [usize; 3], usize, Precision);

/// A cuFFT plan and its work-area bytes; `busy` serialises its stream, work area and execution.
struct Plan {
    handle: i32,
    work: usize,
    ordinal: i32,
    busy: Mutex<()>,
}

impl Drop for Plan {
    fn drop(&mut self) {
        // cufftDestroy frees device memory, which waits for work queued on the plan.
        if let (Ok(f), Ok(_cur)) = (libs::get(), primary(self.ordinal)) {
            // SAFETY: the plan is live and this is its last user.
            let _ = unsafe { (f.plan_destroy)(self.handle) };
        }
    }
}

/// `ordinal`'s plan cache.
fn cache(ordinal: i32) -> Result<&'static Lru> {
    usize::try_from(ordinal)
        .ok()
        .and_then(|o| CACHES.get(o))
        .ok_or_else(|| {
            Error::Unsupported(format!("cuFFT plan cache: device {ordinal} >= {DEVICES}"))
        })
}

/// The `gpu.provenance()` row of the cuFFT plan cache.
pub fn provenance() -> Result<(&'static str, String)> {
    CACHES[0].provenance()
}

/// Plans `ordinal`'s cache holds (tests).
#[cfg(test)]
pub(crate) fn held(ordinal: i32) -> usize {
    cache(ordinal).map_or(0, |c| c.len())
}

/// The cached plan of `key`, else a new one (the device's context must be current).
fn plan_of(key: PlanKey) -> Result<Arc<Plan>> {
    cache(key.0)?.get_or_make(format!("{key:?}"), || make_plan(key))
}

/// The plan of `batch` contiguous grids of `key.1`'s non-zero dims and its work-area bytes.
fn make_plan(key: PlanKey) -> Result<Plan> {
    let (ordinal, dims, batch, precision) = key;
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
    Ok(Plan {
        handle,
        work,
        ordinal,
        busy: Mutex::new(()),
    })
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
    plan_of(k).map(|p| p.work)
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
    let cached = plan_of(k)?;
    let own: Plan;
    // A plan in use on another thread is never waited on: this call plans its own.
    let (plan, _busy) = match cached.busy.try_lock() {
        Ok(g) => (&*cached, g),
        Err(_) => {
            own = make_plan(k)?;
            let g = own
                .busy
                .try_lock()
                .map_err(|_| rt("cuFFT plan", "contended"))?;
            (&own, g)
        }
    };
    let (handle, need) = (plan.handle, plan.work);
    if work.1 < need {
        return Err(Error::Value(format!(
            "cuFFT work area of {} bytes, the plan needs {need}",
            work.1
        )));
    }
    let dir = if inverse { 1 } else { -1 };
    let p = |v: u64| v as usize as *mut c_void;
    // SAFETY: live plan, caller-vouched buffers; `_busy` serialises the plan's state.
    unsafe {
        libs::check("cufftSetStream", (f.set_stream)(handle, p(l.stream())))?;
        libs::check("cufftSetWorkArea", (f.set_work_area)(handle, p(work.0)))?;
        if precision == Precision::C128 {
            libs::check("cufftExecZ2Z", (f.exec_z2z)(handle, p(src), p(dst), dir))
        } else {
            libs::check("cufftExecC2C", (f.exec_c2c)(handle, p(src), p(dst), dir))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SPECTRAMR_<WHAT>`, else the active venv's `nvidia/<pkg>/lib/<file>`, as `nvrtc_tests`.
    fn venv_lib(env: &str, pkg: &str, file: &str) -> Option<std::path::PathBuf> {
        if let Some(p) = std::env::var_os(env) {
            return Some(p.into());
        }
        let venv = std::path::PathBuf::from(std::env::var_os("VIRTUAL_ENV")?);
        std::fs::read_dir(venv.join("lib"))
            .ok()?
            .flatten()
            .map(|d| {
                d.path()
                    .join(format!("site-packages/nvidia/{pkg}/lib/{file}"))
            })
            .find(|p| p.is_file())
    }

    #[test]
    fn the_cache_never_grows_past_its_cap() {
        let libs = venv_lib("SPECTRAMR_CUFFT", "cufft", "libcufft.so.11").zip(venv_lib(
            "SPECTRAMR_NVRTC",
            "cuda_nvrtc",
            "libnvrtc.so.12",
        ));
        let Some((cufft, nvrtc)) = libs else {
            eprintln!(
                "SKIPPED the_cache_never_grows_past_its_cap: no cuFFT/NVRTC (set SPECTRAMR_CUFFT and SPECTRAMR_NVRTC, or activate a venv)"
            );
            return;
        };
        if let Err(e) = libs::init(&cufft, &nvrtc) {
            eprintln!("SKIPPED the_cache_never_grows_past_its_cap: {e}");
            return;
        }
        let _cur = match primary(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIPPED the_cache_never_grows_past_its_cap: no CUDA device 0 ({e})");
                return;
            }
        };
        let cap = cache(0).unwrap().capacity().unwrap().0;
        for i in 0..cap + 3 {
            work_bytes_at(0, &[8, 8 + i], 1, Precision::C64).unwrap();
            assert!(held(0) <= cap, "{} plans held, cap {cap}", held(0));
        }
        // Plans were really made on the device: the cache is full, not empty.
        assert_eq!(held(0), cap);
        eprintln!(
            "RAN the_cache_never_grows_past_its_cap on device 0: {cap} plans held, cap {cap}"
        );
    }
}
