//! The registered NEX average of a repetition group on CUDA tensors (`--features cuda`): the host
//! path of `kernels::repetition::nex` as NVRTC kernels (`nex.cu`) and one batched cuFFT, enqueued
//! on torch's stream over a workspace tensor torch owns.
//!
//! On the device, in order: per later repetition the float64 cross-power over the central window,
//! the coarse peak of its inverse transform (cuFFT) and the sub-pixel peak of a matrix DFT around
//! it; then each later repetition translated onto the first; then the phase of every `(slice,
//! coil)` plane against the first and the mean. Peaks and shifts stay on the device between steps.
//!
//! What crosses to the host, once and by design: the `n x 2` shifts (down), which the caller stamps
//! into the file and which synchronise the stream. The repetition pointer table goes up (`n`
//! words). A complex128 tensor raises: cuFFT here is complex64.

use crate::backend::cuda::runtime::common::{aligned, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module, rt};
use crate::core::error::{Error, Result};
use crate::kernels::repetition::combine::{Combine, Mode, plan as resolve};
use crate::kernels::repetition::nex::{Registration, check};
use crate::kernels::repetition::register::{UPSAMPLE, window};
use cudarc::driver::sys;
use estimate::{Ws, estimate, grid};

mod estimate;

pub(crate) static MODULE: Module = Module {
    name: "nex.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("nex.cu")
    ),
    kernels: &[
        "nx_argmax_f32",
        "nx_argmax_f64",
        "nx_cross",
        "nx_prep",
        "nx_surface",
        "nx_table",
        "nx_mixrows",
        "nx_mixcols",
        "nx_fine",
        "nx_commit",
        "nx_register",
        "nx_inner",
        "nx_mean",
    ],
};

/// Grid points of the sub-pixel search per axis (`3 * UPSAMPLE` rounded up to half).
pub(super) const REGION: usize = (3 * UPSAMPLE).div_ceil(2);

/// Byte offsets into the caller's workspace, each 256-aligned.
#[derive(Clone, Copy, Debug)]
struct Layout {
    cross: usize,
    buf: usize,
    surf: usize,
    t1: usize,
    t2: usize,
    fine: usize,
    ty: usize,
    tx: usize,
    peaks: usize,
    shifts: usize,
    moved: usize,
    rot: usize,
    ptrs: usize,
    fft: usize,
    bytes: usize,
}

fn layout(l: &Launch, device: i32, n: usize, [s, c, h, w]: [usize; 4]) -> Result<Layout> {
    let mut at = 0usize;
    let mut take = |b: usize| {
        let o = at;
        at += aligned(b);
        o
    };
    let cross = take(c * h * w * 16);
    let buf = take(c * h * w * 8);
    let surf = take(h * w * 4);
    let t1 = take(c * REGION * w * 16);
    let t2 = take(c * REGION * REGION * 16);
    let fine = take(REGION * REGION * 8);
    let ty = take(REGION * h * 16);
    let tx = take(REGION * w * 16);
    let peaks = take(8);
    let shifts = take(n * 16);
    let moved = take(n.saturating_sub(1) * s * c * h * w * 8);
    let rot = take(n * s * c * 8);
    let ptrs = take(n * 8);
    let fft = take(plan::work_bytes(l, device, h, w, c)?);
    Ok(Layout {
        cross,
        buf,
        surf,
        t1,
        t2,
        fine,
        ty,
        tx,
        peaks,
        shifts,
        moved,
        rot,
        ptrs,
        fft,
        bytes: at,
    })
}

/// Workspace bytes of the average of `n` repetitions of `shape` on `device`.
pub fn workspace(n: usize, shape: [usize; 4], device: i32, stream: u64) -> Result<usize> {
    check(n, shape)?;
    let l = Launch::new(&MODULE, device, stream)?;
    layout(&l, device, n, shape).map(|y| y.bytes)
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

/// Each repetition's shift against the first (or the supplied ones), and the `(start, end)` window
/// they were estimated on (`None` when supplied).
type Shifts = (Vec<(f64, f64)>, Option<(usize, usize)>);

/// `_average_reps` of the complex64 `(S, C, H, W)` device tensors at `reps` under `spec` into
/// `out`, on `device`'s `stream`: the owner's mode, exclusion and pair, the shifts estimated
/// against the first repetition or supplied in `spec` (which need `Registration::None`). `work` is
/// a workspace of at least [`workspace`] bytes, 256-aligned. `out` must not overlap a repetition.
pub fn average_device(
    reps: &[u64],
    shape: [usize; 4],
    (registration, spec): (Registration, &Combine<'_>),
    (device, stream): (i32, u64),
    out: u64,
    work: (u64, usize),
) -> Result<Shifts> {
    let n = reps.len();
    check(n, shape)?;
    let plan = resolve(n, spec)?;
    if spec.shifts.is_some() && registration == Registration::Translation {
        return Err(Error::Value(
            "NEX shifts were supplied, so registration must be 'none': they replace the estimate"
                .into(),
        ));
    }
    let [s, c, h, w] = shape;
    let l = Launch::new(&MODULE, device, stream)?;
    let y = layout(&l, device, n, shape)?;
    if work.1 < y.bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "NEX workspace of {} bytes at {:#x}, the average needs {} bytes 256-aligned",
            work.1, work.0, y.bytes
        )));
    }
    let ws = Ws {
        base: work.0,
        bytes: work.1,
        y,
    };
    let win = window(s);
    let estimate_shifts = spec.shifts.is_none() && registration == Registration::Translation;
    l.zero(ws.addr(y.shifts), n * 16)?;
    if let Some(given) = spec.shifts {
        let flat: Vec<f64> = given.iter().flat_map(|&(dy, dx)| [dy, dx]).collect();
        l.upload(ws.addr(y.shifts), &flat)?;
    }
    let vol = (s * c * h * w * 8) as u64;
    if estimate_shifts {
        for (j, &rep) in reps.iter().enumerate().skip(1) {
            let window = (win.start, win.len());
            estimate((&l, device), &ws, shape, window, (reps[0], rep), j)?;
        }
    }
    let register = spec.shifts.is_some() || estimate_shifts;
    let mut views = Vec::with_capacity(plan.kept.len());
    let mut slot = 0u64;
    for &j in &plan.kept {
        if !register || j == plan.anchor {
            views.push(reps[j]);
            continue;
        }
        let moved = ws.addr(y.moved) + slot * vol;
        slot += 1;
        let mut a = [
            Arg::P(reps[j]),
            Arg::P(moved),
            ws.at(y.shifts),
            u(plan.anchor),
            u(j),
            u(s * c),
            u(h),
            u(w),
        ];
        l.run("nx_register", grid(h * w)?, 256, &mut a)?;
        views.push(moved);
    }
    let planes = u32::try_from(s * c)
        .map_err(|_| Error::Unsupported(format!("{} planes exceed one launch", s * c)))?;
    let align = spec.mode != Mode::ComplexMean;
    if align {
        for (q, &v) in views.iter().enumerate() {
            let mut a = [
                Arg::P(v),
                Arg::P(reps[plan.anchor]),
                ws.at(y.rot),
                u(q),
                u(h * w),
            ];
            l.run("nx_inner", (planes, 1), 256, &mut a)?;
        }
    }
    l.upload(ws.addr(y.ptrs), &views)?;
    let k = match spec.mode {
        Mode::RepPair => 1.0f32,
        _ => (1.0 / views.len() as f64) as f32,
    };
    let mut a = [
        ws.at(y.ptrs),
        ws.at(y.rot),
        Arg::P(out),
        u(views.len()),
        u(s * c),
        u(h * w),
        Arg::F(k),
        u(usize::from(align)),
    ];
    l.run("nx_mean", grid(s * c * h * w)?, 256, &mut a)?;
    match (spec.shifts, estimate_shifts) {
        (Some(given), _) => Ok((given.to_vec(), None)),
        (None, false) => Ok((vec![(0.0, 0.0); n], Some((win.start, win.end)))),
        (None, true) => {
            let flat: Vec<f64> = download(ws.addr(y.shifts), n * 2, stream)?;
            let shifts = flat
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0], p[1]))
                .collect();
            Ok((shifts, Some((win.start, win.end))))
        }
    }
}
