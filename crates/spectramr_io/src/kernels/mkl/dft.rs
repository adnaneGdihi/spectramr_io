//! Centred FFTs (`Conv::Centred`) over the trailing one or two axes by MKL DFTI, for lengths that
//! are all even: `fftshift(F(ifftshift(x)))` is the plain DFT between two exact `(-1)^(i+j)`
//! modulations, the second one also by `(-1)^(sum n/2)`, so no shift copy is made. Scaling
//! `1/sqrt(N)` is DFTI's, in both directions.
//!
//! Work is cut into groups of a fixed number of transforms that depends on the shape only, never
//! on the thread count, so the output is bitwise the same at any thread count (MKL may vectorise
//! across the transforms of one call). Committed descriptors are pooled per (precision, lengths,
//! group) in a bounded cache; a descriptor is used by one thread at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::fft::{Dir, FftReal};
use super::ffi::Dfti;
use num_complex::Complex;
use std::collections::HashMap;
use std::ffi::{CStr, c_int, c_long, c_void};
use std::sync::Mutex;

const SINGLE: c_int = 35;
const DOUBLE: c_int = 36;
const COMPLEX: c_int = 32;
const NUMBER_OF_TRANSFORMS: c_int = 7;
const INPUT_DISTANCE: c_int = 14;
const OUTPUT_DISTANCE: c_int = 15;
const FORWARD_SCALE: c_int = 4;
const BACKWARD_SCALE: c_int = 5;

/// Elements one group of transforms covers at most (about 256 KiB of complex64, an L2's worth).
const GROUP_ELEMS: usize = 32 * 1024;
/// Descriptors kept across all keys; past it the whole pool is dropped and rebuilt on demand.
const POOL_CAP: usize = 64;

pub(super) struct Desc(*mut c_void, Dfti);
// SAFETY: a committed descriptor is only used by the thread that took it out of the pool.
unsafe impl Send for Desc {}

impl Drop for Desc {
    fn drop(&mut self) {
        // SAFETY: a handle from `DftiCreateDescriptor`, freed once.
        unsafe { (self.1.free)(&mut self.0) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    double: bool,
    lens: [usize; 2],
    dims: usize,
    group: usize,
}

pub(super) type Pool = Option<HashMap<Key, Vec<Desc>>>;
/// `super::fork` holds it across a fork.
pub(super) static POOL: Mutex<Pool> = Mutex::new(None);

fn status(d: &Dfti, s: c_long, what: &str) -> Result<()> {
    if s == 0 {
        return Ok(());
    }
    // SAFETY: DftiErrorMessage returns a static NUL-terminated string.
    let m = unsafe { CStr::from_ptr((d.message)(s)) }.to_string_lossy();
    Err(Error::Runtime(format!("MKL DFTI {what}: {m}")))
}

fn create(k: Key) -> Result<Desc> {
    let d = super::lib()?.dfti;
    let n: usize = k.lens[..k.dims].iter().product();
    let lens: [c_long; 2] = [k.lens[0] as c_long, k.lens[1] as c_long];
    let prec = if k.double { DOUBLE } else { SINGLE };
    let mut h: *mut c_void = std::ptr::null_mut();
    // SAFETY: the DFTI prototypes of `mkl_dfti.h`; a 1-D descriptor takes the length by value,
    // a multi-dimensional one a pointer to `dims` lengths. A scale is a C vararg, so it travels
    // as double for either precision (C promotes float).
    unsafe {
        let s = if k.dims == 1 {
            (d.create)(&mut h, prec, COMPLEX, 1, lens[0])
        } else {
            (d.create)(&mut h, prec, COMPLEX, k.dims as c_long, lens.as_ptr())
        };
        status(&d, s, "create")?;
        let desc = Desc(h, d);
        status(
            &d,
            (d.set)(h, NUMBER_OF_TRANSFORMS, k.group as c_long),
            "count",
        )?;
        status(&d, (d.set)(h, INPUT_DISTANCE, n as c_long), "idist")?;
        status(&d, (d.set)(h, OUTPUT_DISTANCE, n as c_long), "odist")?;
        let scale = 1.0f64 / (n as f64).sqrt();
        status(&d, (d.set)(h, FORWARD_SCALE, scale), "fscale")?;
        status(&d, (d.set)(h, BACKWARD_SCALE, scale), "bscale")?;
        status(&d, (d.commit)(h), "commit")?;
        Ok(desc)
    }
}

fn take(k: Key) -> Result<Desc> {
    let got = POOL
        .lock()
        .ok()
        .and_then(|mut p| p.get_or_insert_with(HashMap::new).get_mut(&k)?.pop());
    match got {
        Some(d) => Ok(d),
        None => create(k),
    }
}

fn give(k: Key, d: Desc) {
    if let Ok(mut p) = POOL.lock() {
        let m = p.get_or_insert_with(HashMap::new);
        if m.values().map(Vec::len).sum::<usize>() >= POOL_CAP {
            m.clear();
        }
        m.entry(k).or_default().push(d);
    }
}

/// Whether DFTI computes this shape (all transformed lengths even and in `c_long`).
pub fn supports(lens: &[usize]) -> bool {
    (1..=2).contains(&lens.len()) && lens.iter().all(|&n| n >= 2 && n.is_multiple_of(2))
}

/// Transforms per group: whole planes up to [`GROUP_ELEMS`], at least one.
pub fn group(plane: usize) -> usize {
    (GROUP_ELEMS / plane.max(1)).max(1)
}

/// The centred transform over the trailing `lens` of every plane of `dst` (read from `src` when
/// given), on `threads` threads.
pub fn centred<T: FftReal>(
    src: Option<&[Complex<T>]>,
    dst: &mut [Complex<T>],
    lens: &[usize],
    dir: Dir,
    threads: usize,
) -> Result<()> {
    debug_assert!(supports(lens));
    let plane: usize = lens.iter().product();
    let g = group(plane);
    let w = lens[lens.len() - 1];
    let flip = lens.iter().map(|n| n / 2).sum::<usize>() % 2;
    let two_d = lens.len() == 2;
    let key = Key {
        double: size_of::<T>() == 8,
        lens: [lens[0], *lens.get(1).unwrap_or(&1)],
        dims: lens.len(),
        group: g,
    };
    super::lib()?;
    scoped_par::try_for_each_run(dst, g * plane, threads, |first, run| -> Result<()> {
        let mut full: Option<Desc> = None;
        for (k, chunk) in run.chunks_mut(g * plane).enumerate() {
            let at = (first + k) * g * plane;
            match src {
                Some(s) => super::super::math::sign::copy_alternating(
                    &s[at..at + chunk.len()],
                    chunk,
                    w,
                    two_d,
                    0,
                ),
                None => super::super::math::sign::alternate(chunk, w, two_d, 0),
            }
            let count = chunk.len() / plane;
            let kk = Key {
                group: count,
                ..key
            };
            let d = match full.take() {
                Some(d) if count == g => d,
                other => {
                    if let Some(d) = other {
                        give(key, d);
                    }
                    take(kk)?
                }
            };
            // SAFETY: `chunk` holds `count` contiguous planes of `plane` complex values of the
            // descriptor's precision; in-place compute.
            let s = unsafe {
                match dir {
                    Dir::Forward => (d.1.forward)(d.0, chunk.as_mut_ptr().cast()),
                    Dir::Inverse => (d.1.backward)(d.0, chunk.as_mut_ptr().cast()),
                }
            };
            let r = status(&d.1, s, "compute");
            if count == g {
                full = Some(d);
            } else {
                give(kk, d);
            }
            r?;
            super::super::math::sign::alternate(chunk, w, two_d, flip);
        }
        if let Some(d) = full {
            give(key, d);
        }
        Ok(())
    })
}
