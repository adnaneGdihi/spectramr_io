//! The degradations on whole batches already on a CUDA device (`--features cuda`): torch owns
//! the input, the output, a workspace tensor and the stream; this enqueues NVRTC kernels and
//! cuFFT transforms on that stream and never synchronises, allocates or copies to the host.
//!
//! A call runs every check of [`super::apply`] (the shared `context`), binds the op's options
//! through its own `Spec` (the one option reader), takes the op's host-side plan (draw tables,
//! factors; the same function the host kernel calls) and uploads it into the workspace, then runs
//! the op's device body. Random fields the host plan does not tabulate are generated on the
//! device from the call's stream at the host's counters, bitwise (`kernels.cu`, `normal_f32`).
//! Injected (parity) draws are refused: they are `degrade_into`'s. Values match the host path to
//! the FFT's rounding (cuFFT against rustfft) and libm against CUDA's `sincosf`/`hypotf`.
//!
//! Input `(B, C, H, W)` complex64 or float32, `out` of the same shape and dtype, not
//! overlapping it; a real input is lifted to complex and the result returned as `|y|`, as the
//! host's `domain` does. Workspace: [`Layout`].

mod dev;
mod ops;

pub(super) use dev::Dev;
use dev::{abs, lift};

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::cuda::plan;
use super::super::kernels::cuda::rt::{Arg, Launch, Module};
use super::{Call, Ctx, Draws, Inputs, Source, context};

static MODULE: Module = Module {
    name: "degrade.cu",
    source: concat!(
        include_str!("../../kernels/cuda/rng.cu"),
        include_str!("kernels.cu")
    ),
    kernels: &[
        "st_lift",
        "st_abs",
        "st_window",
        "st_rigid_render",
        "st_rigid_gather",
        "st_draws",
        "st_sumsq",
        "st_sigma",
        "st_corr_noise",
        "st_add_shifted",
    ],
};

/// Partial sums per sample of `st_sumsq` (its `RBLK`).
pub(super) const RBLK: usize = 256;
pub(super) const BLOCK: u32 = 256;

/// Where a device op left its answer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    /// In the complex output.
    Written,
    /// The complexified input is the answer (a host kernel's `Done` without a change).
    Unchanged,
    /// `x` itself, unlifted (the host's `Applied::Identity`).
    Identity,
}

/// An op's device body on complex `(x, out)`.
type Run = fn(&Dev, &Ctx, &[(String, Meta)], (u64, u64)) -> Result<Outcome>;

/// The registry ops the device stage runs.
const OPS: [(&str, Run); 7] = [
    ("rigid_motion", ops::rigid),
    ("correlated_coil_noise", ops::corr),
    ("gibbs", ops::gibbs),
    ("recon_apodization", ops::apodization),
    ("zero_fill_interp", ops::zero_fill),
    ("t2star_blur", ops::t2star),
    ("slice_pve", ops::slice_pve),
];

/// The `(source, axis)` names the device stage runs.
pub fn names() -> Vec<(&'static str, &'static str)> {
    OPS.iter()
        .map(|(n, _)| (Source::Registry.label(), *n))
        .collect()
}

fn lookup(source: Source, name: &str) -> Result<Run> {
    super::check_name(source, name)?;
    match (source, OPS.iter().find(|(n, _)| *n == name)) {
        (Source::Registry, Some((_, f))) => Ok(*f),
        _ => Err(Error::Unsupported(format!(
            "{}/{name} has no CUDA stage yet; the device stage runs physics_registry {:?} \
             (degrade_into runs every op on the host)",
            source.label(),
            OPS.iter().map(|(n, _)| *n).collect::<Vec<_>>()
        ))),
    }
}

/// Byte offsets into the caller's workspace, each 256-byte aligned: the complex scratch `buf`
/// (`B C H W`), the lifted input and complex output of a real call, the host tables, the
/// reduction partials and the cuFFT work area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub buf: usize,
    pub lift: usize,
    pub lift_out: usize,
    pub tab: usize,
    pub tab_bytes: usize,
    pub part: usize,
    pub sigma: usize,
    pub fft: usize,
    pub fft_bytes: usize,
    pub bytes: usize,
}

fn layout(l: &Launch, ordinal: i32, shape: [usize; 4], real: bool) -> Result<Layout> {
    let [b, c, h, w] = shape;
    let n = b * c * h * w;
    let tab_bytes = 4 * (h * w + 4 * (h + w) + b * (2 * h + 32) + 2 * c * c + 64);
    let fft_bytes = plan::work_bytes(l, ordinal, h, w, b * c)?;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    let complex = 8 * n;
    Ok(Layout {
        buf: take(complex),
        lift: take(if real { complex } else { 0 }),
        lift_out: take(if real { complex } else { 0 }),
        tab: take(tab_bytes),
        tab_bytes,
        part: take(8 * b * RBLK),
        sigma: take(4 * b),
        fft: take(fft_bytes),
        fft_bytes,
        bytes: at,
    })
}

/// The workspace bytes of `call` on `real` (float32) input on device `ordinal`.
pub fn workspace(call: &Call, real: bool, ordinal: i32) -> Result<Layout> {
    lookup(call.source, call.name)?;
    let l = Launch::new(&MODULE, ordinal, 0)?;
    layout(&l, ordinal, call.shape, real)
}

fn check_shape(shape: [usize; 4]) -> Result<()> {
    if shape.contains(&0) || shape.iter().any(|&d| u32::try_from(d).is_err()) {
        return Err(Error::Value(format!(
            "shape {shape:?} must have every dimension in [1, 2^32)"
        )));
    }
    Ok(())
}

/// The device pointers of one call: input, output and the workspace `(pointer, bytes)`.
pub struct Buffers {
    pub x: u64,
    pub out: u64,
    pub workspace: (u64, usize),
}

/// Degrade the device batch `x` into `out` on `ordinal`'s `stream`, as [`super::apply`] would.
pub fn apply(
    call: &Call,
    real: bool,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<()> {
    let run = lookup(call.source, call.name)?;
    check_shape(call.shape)?;
    let draws = Draws::default();
    let (_, ctx) = context(call, opts, &draws, inputs)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let lay = layout(&l, ordinal, call.shape, real)?;
    if buffers.workspace.1 < lay.bytes {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the call needs {}",
            buffers.workspace.1, lay.bytes
        )));
    }
    let dev = Dev {
        l,
        ordinal,
        shape: call.shape,
        ws: buffers.workspace.0,
        lay,
    };
    let n = dev.elems();
    let (xc, oc) = if real {
        let (a, b) = (dev.at(lay.lift), dev.at(lay.lift_out));
        lift(&dev, buffers.x, a)?;
        (a, b)
    } else {
        (buffers.x, buffers.out)
    };
    let outcome = run(&dev, &ctx, opts, (xc, oc))?;
    let bytes = n * if real { 4 } else { 8 };
    match (outcome, real) {
        (Outcome::Identity, _) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, false) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, true) => abs(&dev, xc, buffers.out)?,
        (Outcome::Written, true) => abs(&dev, oc, buffers.out)?,
        (Outcome::Written, false) => {}
    }
    Ok(())
}

/// `n` values of the call stream `seed`'s float32 normal (else uniform) from `start` into the
/// device buffer `out`: the device generator, for tests against `rng::Stream`.
pub fn draws(
    ordinal: i32,
    stream: u64,
    seed: u64,
    start: u64,
    n: usize,
    normal: bool,
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let mut a = [
        Arg::P(out),
        Arg::L(n as u64),
        Arg::L(seed),
        Arg::L(start),
        Arg::U(normal.into()),
    ];
    l.run("st_draws", Dev::grid(n)?, BLOCK, &mut a)
}

/// The call seed's stream key of `(source, axis)` under `master_seed` (what [`draws`] takes).
pub fn stream_seed(source: Source, name: &str, master_seed: i128) -> Result<u64> {
    super::axis_seed(source, name, master_seed)
}
