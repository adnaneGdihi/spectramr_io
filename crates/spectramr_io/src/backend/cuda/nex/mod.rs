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

use crate::backend::cuda::runtime::common::{aligned, u_checked};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module, rt};
use crate::core::error::{Error, Result};
use crate::kernels::repetition::nex::{Registration, check};
use crate::kernels::repetition::register::{UPSAMPLE, window};
use cudarc::driver::sys;

static MODULE: Module = Module {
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
const REGION: usize = (3 * UPSAMPLE).div_ceil(2);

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

fn grid(total: usize) -> Result<(u32, u32)> {
    let b = total.div_ceil(256).clamp(1, 1 << 20);
    Ok((
        u32::try_from(b).map_err(|_| Error::Unsupported("grid too large".into()))?,
        1,
    ))
}

/// The workspace and where its parts sit.
struct Ws {
    base: u64,
    bytes: usize,
    y: Layout,
}

impl Ws {
    fn at(&self, o: usize) -> Arg {
        Arg::P(self.base + o as u64)
    }
    fn addr(&self, o: usize) -> u64 {
        self.base + o as u64
    }
}

/// The shift of repetition `j` against the first, left in the workspace's shift table.
fn estimate(
    (l, device): (&Launch, i32),
    ws: &Ws,
    shape: [usize; 4],
    (start, len): (usize, usize),
    (anchor, rep): (u64, u64),
    j: usize,
) -> Result<()> {
    let [_, c, h, w] = shape;
    let (y, slice) = (&ws.y, c * h * w);
    let off = (start * slice * 8) as u64;
    let mut a = [
        Arg::P(anchor + off),
        Arg::P(rep + off),
        ws.at(y.cross),
        u_checked(len)?,
        Arg::L(slice as u64),
    ];
    l.run("nx_cross", grid(slice)?, 256, &mut a)?;
    let mut a = [
        ws.at(y.cross),
        ws.at(y.buf),
        u_checked(c)?,
        u_checked(h)?,
        u_checked(w)?,
    ];
    l.run("nx_prep", grid(slice)?, 256, &mut a)?;
    let fft = (ws.addr(y.fft), ws.bytes - y.fft);
    let buf = ws.addr(y.buf);
    plan::fft2(l, device, (h, w), c, buf, buf, fft, true)?;
    let scale = Arg::F(1.0 / ((h * w) as f32).sqrt());
    let mut a = [
        ws.at(y.buf),
        ws.at(y.surf),
        u_checked(c)?,
        u_checked(h)?,
        u_checked(w)?,
        scale,
    ];
    l.run("nx_surface", grid(h * w)?, 256, &mut a)?;
    let mut a = [
        ws.at(y.surf),
        u_checked(h * w)?,
        ws.at(y.peaks),
        u_checked(0)?,
    ];
    l.run("nx_argmax_f32", (1, 1), 256, &mut a)?;
    for (axis, n, table) in [(0usize, h, y.ty), (1, w, y.tx)] {
        let mut a = [
            ws.at(y.peaks),
            ws.at(table),
            u_checked(h)?,
            u_checked(w)?,
            u_checked(REGION)?,
            u_checked(UPSAMPLE)?,
            u_checked(axis)?,
        ];
        l.run("nx_table", grid(REGION * n)?, 256, &mut a)?;
    }
    let mut a = [
        ws.at(y.cross),
        ws.at(y.ty),
        ws.at(y.t1),
        u_checked(c)?,
        u_checked(h)?,
        u_checked(w)?,
        u_checked(REGION)?,
    ];
    l.run("nx_mixrows", grid(c * REGION * w)?, 256, &mut a)?;
    let mut a = [
        ws.at(y.t1),
        ws.at(y.tx),
        ws.at(y.t2),
        u_checked(c)?,
        u_checked(w)?,
        u_checked(REGION)?,
    ];
    l.run("nx_mixcols", grid(c * REGION * REGION)?, 256, &mut a)?;
    let mut a = [
        ws.at(y.t2),
        ws.at(y.fine),
        u_checked(c)?,
        u_checked(REGION)?,
    ];
    l.run("nx_fine", grid(REGION * REGION)?, 256, &mut a)?;
    let mut a = [
        ws.at(y.fine),
        u_checked(REGION * REGION)?,
        ws.at(y.peaks),
        u_checked(1)?,
    ];
    l.run("nx_argmax_f64", (1, 1), 256, &mut a)?;
    let mut a = [
        ws.at(y.peaks),
        ws.at(y.shifts),
        u_checked(j)?,
        u_checked(h)?,
        u_checked(w)?,
        u_checked(REGION)?,
        u_checked(UPSAMPLE)?,
    ];
    l.run("nx_commit", (1, 1), 1, &mut a)
}

/// Each repetition's shift against the anchor, and the `(start, end)` window it was estimated on.
type Shifts = (Vec<(f64, f64)>, (usize, usize));

/// The registered phase-aligned mean of the complex64 `(S, C, H, W)` device tensors at `reps`
/// (the first is the anchor) into `out`, on `device`'s `stream`; returns each repetition's shift
/// against the first and the window they were estimated on. `work` is a workspace of at least
/// [`workspace`] bytes, 256-aligned. `out` must not overlap a repetition.
pub fn average_device(
    reps: &[u64],
    shape: [usize; 4],
    registration: Registration,
    (device, stream): (i32, u64),
    out: u64,
    work: (u64, usize),
) -> Result<Shifts> {
    let n = reps.len();
    check(n, shape)?;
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
    l.zero(ws.addr(y.shifts), n * 16)?;
    let vol = (s * c * h * w * 8) as u64;
    let mut views = vec![reps[0]];
    for (j, &rep) in reps.iter().enumerate().skip(1) {
        if registration == Registration::None {
            views.push(rep);
            continue;
        }
        let window = (win.start, win.len());
        estimate((&l, device), &ws, shape, window, (reps[0], rep), j)?;
        let moved = ws.addr(y.moved) + (j as u64 - 1) * vol;
        let mut a = [
            Arg::P(rep),
            Arg::P(moved),
            ws.at(y.shifts),
            u_checked(j)?,
            u_checked(s * c)?,
            u_checked(h)?,
            u_checked(w)?,
        ];
        l.run("nx_register", grid(h * w)?, 256, &mut a)?;
        views.push(moved);
    }
    let planes = u32::try_from(s * c)
        .map_err(|_| Error::Unsupported(format!("{} planes exceed one launch", s * c)))?;
    for (j, &v) in views.iter().enumerate() {
        let mut a = [
            Arg::P(v),
            Arg::P(reps[0]),
            ws.at(y.rot),
            u_checked(j)?,
            u_checked(h * w)?,
        ];
        l.run("nx_inner", (planes, 1), 256, &mut a)?;
    }
    l.upload(ws.addr(y.ptrs), &views)?;
    let k = Arg::F((1.0 / n as f64) as f32);
    let mut a = [
        ws.at(y.ptrs),
        ws.at(y.rot),
        Arg::P(out),
        u_checked(n)?,
        u_checked(s * c)?,
        u_checked(h * w)?,
        k,
    ];
    l.run("nx_mean", grid(s * c * h * w)?, 256, &mut a)?;
    let flat: Vec<f64> = download(ws.addr(y.shifts), n * 2, stream)?;
    let shifts = flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .collect();
    Ok((shifts, (win.start, win.end)))
}
