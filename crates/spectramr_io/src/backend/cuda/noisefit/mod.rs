//! The self-calibrated noise-covariance fit on a CUDA tensor (`--features cuda`): the heavy work of
//! `coils::noisefit::fit_host` as NVRTC kernels (`noisefit.cu`) and one batched cuFFT, enqueued on
//! torch's stream over a workspace tensor torch owns.
//!
//! On the device, in order: the column mask and `ifftshift` copy, the inverse FFT of every
//! `(slice, coil)` plane, the ACS window copy, per-pixel `M_q`, eigendecomposition, null projector,
//! the per-chunk normal-equation sums and their fixed-order total.
//!
//! What crosses to the host, each a documented step and never a fallback: the support mask (`W`
//! bytes up); the ACS window of every slice (`S C 24 24` complex64, down) whose calibration (Gram
//! and eigh of `(k^2 C)^2`, the same code as the host path) runs on the host and returns as the
//! `R` tables (`S (2k-1)^2 C^2` complex128, up); and the totals (`C^4 + C^2` complex128, down),
//! where the `C^2 x C^2` solve runs as on the host and the `C x C` result goes back up. The two
//! downloads synchronise the stream. A complex128 tensor raises: cuFFT here is complex64.

use crate::backend::cuda::runtime::common::aligned;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module, rt};
use crate::coils::noisefit::accum::{partial_len, twiddles};
use crate::coils::noisefit::{self, Calibration, Fit, Policy, fit_support};
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::kernels::math::axis::centred;
use cudarc::driver::sys;
use num_complex::Complex;

pub(crate) static MODULE: Module = Module {
    name: "noisefit.cu",
    source: include_str!("noisefit.cu"),
    kernels: &["nf_prep", "nf_acs", "nf_pixels", "nf_partials", "nf_reduce"],
};

const BLOCK: u32 = 128;
/// Scratch bytes the per-pixel eigensolver may hold across all its threads.
const SCRATCH_BUDGET: usize = 16 << 20;
/// Bytes of chunk sums the fit may hold.
const PART_BUDGET: usize = 32 << 20;
const MAX_CHUNKS: usize = 256;

/// Byte offsets into the caller's workspace, each 256-aligned, and the sizes the kernels run on.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    img: usize,
    acs: usize,
    rtab: usize,
    twy: usize,
    twx: usize,
    cols: usize,
    scr: usize,
    pz: usize,
    part: usize,
    out: usize,
    fft: usize,
    pub bytes: usize,
    threads: usize,
    chunks: usize,
}

fn layout(
    l: &Launch,
    device: i32,
    (s, c, h, w): (usize, usize, usize, usize),
    cal: &Calibration,
) -> Result<Layout> {
    let (rows, cols) = (centred(h, cal.acs_size), centred(w, cal.acs_size));
    let ((r0, r1), (c0, c1)) = ((rows.start, rows.end), (cols.start, cols.end));
    let (cc, span) = (c * c, 2 * cal.kernel_size - 1);
    let ent = cc * cc + cc;
    let threads = (SCRATCH_BUDGET / (32 * cc))
        .clamp(BLOCK as usize, 1 << 14)
        .min((h * w).max(1));
    let threads = threads.div_ceil(BLOCK as usize) * BLOCK as usize;
    let chunks = (PART_BUDGET / (s * ent * 16)).clamp(1, MAX_CHUNKS);
    let mut at = 0usize;
    let mut take = |b: usize| {
        let o = at;
        at += aligned(b);
        o
    };
    let img = take(s * c * h * w * 8);
    let acs = take(s * c * (r1 - r0) * (c1 - c0) * 8);
    let rtab = take(s * span * span * cc * 16);
    let twy = take(h * span * 16);
    let twx = take(w * span * 16);
    let cols = take(w);
    let scr = take(threads * 2 * cc * 16);
    let pz = take(h * w * (cc + c) * 16);
    let part = take(s * chunks * ent * 16);
    let out = take(ent * 16);
    let fft = take(plan::work_bytes(l, device, h, w, s * c)?);
    Ok(Layout {
        img,
        acs,
        rtab,
        twy,
        twx,
        cols,
        scr,
        pz,
        part,
        out,
        fft,
        bytes: at,
        threads,
        chunks,
    })
}

/// Workspace bytes of a fit of `shape` k-space on `device`.
pub fn workspace(
    shape: (usize, usize, usize, usize),
    cal: &Calibration,
    device: i32,
    stream: u64,
) -> Result<usize> {
    noisefit::check(shape, &vec![true; shape.3], cal)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, shape, cal).map(|y| y.bytes)
}

/// Device-to-host copy of `n` values at `src`, ordered after everything queued on `stream`.
fn download<T: Copy + Default>(src: u64, n: usize, stream: u64) -> Result<Vec<T>> {
    let mut v = vec![T::default(); n];
    let st = stream as usize as sys::CUstream;
    // SAFETY: `v` is a live host buffer of `n` values; the caller vouches for the device extent.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            v.as_mut_ptr().cast(),
            src,
            std::mem::size_of_val(v.as_slice()),
            st,
        )
        .result()
        .map_err(|e| rt("cuMemcpyDtoHAsync", e))?;
        sys::cuStreamSynchronize(st)
            .result()
            .map_err(|e| rt("cuStreamSynchronize", e))?;
    }
    Ok(v)
}

fn grid(total: usize) -> Result<(u32, u32)> {
    let b = total.div_ceil(256).clamp(1, 1 << 20);
    Ok((
        u32::try_from(b).map_err(|_| Error::Unsupported("grid too large".into()))?,
        1,
    ))
}

/// `fit_scan_covariance` of the complex64 `(S, C, H, W)` tensor at `k` on `device`'s `stream`,
/// the `(C, C)` complex64 result written to `out`. `work` is a workspace of at least
/// [`workspace`] bytes.
#[allow(clippy::too_many_arguments)]
pub fn fit_device(
    shape: (usize, usize, usize, usize),
    support: &[bool],
    policy: Policy,
    cal: &Calibration,
    max_condition: f64,
    (device, stream): (i32, u64),
    (k, out): (u64, u64),
    work: (u64, usize),
    threads: usize,
) -> Result<Fit> {
    let (s, c, h, w) = shape;
    noisefit::check(shape, support, cal)?;
    let fs = fit_support(support, policy, cal.acs_size)?;
    let l = Launch::new(&MODULE, device, stream)?;
    let y = layout(&l, device, shape, cal)?;
    if work.1 < y.bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "noise-fit workspace of {} bytes at {:#x}, the fit needs {} bytes 256-aligned",
            work.1, work.0, y.bytes
        )));
    }
    let at = |o: usize| work.0 + o as u64;
    let (rows, cols) = (centred(h, cal.acs_size), centred(w, cal.acs_size));
    let ((r0, r1), (c0, c1)) = ((rows.start, rows.end), (cols.start, cols.end));
    let (ah, aw, cc, span) = (r1 - r0, c1 - c0, c * c, 2 * cal.kernel_size - 1);
    let u = |v: usize| Arg::U(v as u32);
    let mask: Vec<u8> = fs.columns.iter().map(|&b| u8::from(b)).collect();
    l.upload(at(y.cols), &mask)?;
    l.run(
        "nf_prep",
        grid(s * c * h * w)?,
        256,
        &mut [
            Arg::P(k),
            Arg::P(at(y.img)),
            Arg::P(at(y.cols)),
            u(s * c),
            u(h),
            u(w),
        ],
    )?;
    plan::fft2(
        &l,
        device,
        (h, w),
        s * c,
        at(y.img),
        at(y.img),
        (at(y.fft), work.1 - y.fft),
        true,
    )?;
    l.run(
        "nf_acs",
        grid(s * c * ah * aw)?,
        256,
        &mut [
            Arg::P(k),
            Arg::P(at(y.acs)),
            u(s * c),
            u(h),
            u(w),
            u(r0),
            u(c0),
            u(ah),
            u(aw),
        ],
    )?;
    let acs: Vec<Complex<f32>> = download(at(y.acs), s * c * ah * aw, stream)?;
    let e = noisefit::espirit_of(cal);
    let mut rtab = Vec::with_capacity(s * span * span * cc);
    for sl in acs.chunks_exact(c * ah * aw) {
        let r =
            crate::coils::espirit::subspace::calibration_correlation(sl, (c, ah, aw), &e, threads)?;
        rtab.extend(r.0);
    }
    l.upload(at(y.rtab), &rtab)?;
    l.upload(at(y.twy), &twiddles(h, cal.kernel_size))?;
    l.upload(at(y.twx), &twiddles(w, cal.kernel_size))?;
    let (ent, npix) = (cc * cc + cc, h * w);
    let blocks = (y.threads / BLOCK as usize) as u32;
    for si in 0..s {
        let mut a = [
            Arg::P(at(y.img) + (si * c * npix * 8) as u64),
            Arg::P(at(y.rtab) + (si * span * span * cc * 16) as u64),
            Arg::P(at(y.twy)),
            Arg::P(at(y.twx)),
            Arg::P(at(y.scr)),
            Arg::P(at(y.pz)),
            u(c),
            u(h),
            u(w),
            u(span),
            u(y.threads),
            Arg::D(cal.eigen_threshold),
            Arg::D(1.0 / (npix as f64).sqrt()),
        ];
        l.run("nf_pixels", (blocks, 1), BLOCK, &mut a)?;
        let mut p = [
            Arg::P(at(y.pz)),
            Arg::P(at(y.part) + (si * y.chunks * ent * 16) as u64),
            u(c),
            u(npix),
            u(y.chunks),
        ];
        l.run("nf_partials", (y.chunks as u32, 1), 256, &mut p)?;
    }
    let mut r = [
        Arg::P(at(y.part)),
        Arg::P(at(y.out)),
        u(s * y.chunks),
        u(ent),
    ];
    l.run("nf_reduce", ((ent as u32).div_ceil(128), 1), 128, &mut r)?;
    let sums: Vec<C64> = download(at(y.out), ent, stream)?;
    let mut total = sums;
    total.resize(partial_len(c), C64::default());
    let fit = noisefit::finish(&total, c, &fs, support, max_condition)?;
    let result: Vec<Complex<f32>> = fit
        .covariance
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    l.upload(out, &result)?;
    Ok(fit)
}
