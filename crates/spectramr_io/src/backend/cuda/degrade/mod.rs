//! The degradations on whole batches already on a CUDA device (`--features cuda`): torch owns
//! the input, the output, a workspace tensor and the stream; this enqueues NVRTC kernels and
//! cuFFT transforms on that stream and never synchronises, allocates or copies to the host.
//!
//! A call runs every check of [`crate::degrade::apply`] (the shared `context`), binds the op's options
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

mod chain;
mod core_lv;
mod cs;
mod dev;
mod fold;
mod kart;
mod kline;
mod knoise;
mod kplan;
mod kpose;
mod krf;
mod levels;
mod module;
mod noise;
mod offres;
mod offres_blur;
mod ops;
pub(crate) mod phys;
mod planned;
pub mod rigid;
mod sense;
mod sense_solve;
mod table;
mod twin;
pub(super) mod volume;

pub use chain::{ChainBuffers, ChainLayout, apply_chain, chain_workspace};
pub(super) use dev::Dev;
use dev::{abs, canon, lift};
pub(crate) use module::MODULE;
pub use planned::{apply_twin_plan, apply_twin_plan_side, twin_plan_workspace};
use table::{Body, lookup};
use table::{Extra, Run, no_extra};
pub use table::{names, reasons};
pub use twin::{DevSide, SideFired};
pub use volume::{apply_volume, volume_workspace};

use crate::backend::cuda::runtime::common::grid_checked;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::status;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::inputs::InputShapes;
use crate::degrade::{Call, Draws, Inputs, Source, context};

/// What an op's workspace size may depend on besides the call and its options: the device, and
/// the shapes (never the values) of the call's inputs.
pub struct WsCtx<'a> {
    pub ordinal: i32,
    pub inputs: &'a InputShapes,
}

/// Partial sums per sample of `st_sumsq` (its `RBLK`).
pub(super) const RBLK: usize = 256;
pub(super) use crate::backend::cuda::runtime::common::BLOCK;

/// Where a device op left its answer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    /// In the complex output; the op wrote its own NaN bytes (a move keeps them).
    Written,
    /// In the complex output, every lane computed: `run` writes the canonical NaN over it.
    Computed,
    /// The complexified input is the answer (a host kernel's `Done` without a change).
    Unchanged,
    /// `x` itself, unlifted (the host's `Applied::Identity`).
    Identity,
}

/// Byte offsets into the caller's workspace, each 256-byte aligned: the complex scratch `buf`
/// (`B C H W`), the lifted input and complex output of a real call, the host tables, the
/// reduction partials, the cuFFT work area and the op's own region (`extra`).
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
    pub extra: usize,
    pub extra_bytes: usize,
    pub bytes: usize,
}

fn layout(
    l: &Launch,
    ordinal: i32,
    shape: [usize; 4],
    real: bool,
    extra_bytes: usize,
) -> Result<Layout> {
    let [b, c, h, w] = shape;
    let n = b * c * h * w;
    let tab_bytes = 4 * (h * w + 4 * (h + w) + b * (2 * h + 32) + 2 * c * c + 64);
    let fft_bytes = plan::work_bytes(l, ordinal, h, w, b * c)?;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at = at.saturating_add(bytes.div_ceil(256).saturating_mul(256));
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
        extra: take(extra_bytes),
        extra_bytes,
        bytes: at,
    })
}

/// Whether a real input is lifted to complex for the body (the native and field bodies run in
/// the input's own dtype).
fn lifts(real: bool, body: Body) -> bool {
    real && matches!(body, Body::Complex(_) | Body::Twin(_))
}

/// Checks the `b`-sample status buffer and zeroes it for an op that writes one.
fn arm_status(l: &Launch, source: Source, name: &str, b: usize, status: u64) -> Result<()> {
    if status != 0 {
        l.check_extent(status, 4 * b, "status")?;
    }
    if reasons(source, name).is_empty() {
        return Ok(());
    }
    if status == 0 {
        return Err(Error::Value(format!(
            "{}/{name} writes a status vector: pass an int32 ({b},) status buffer",
            source.label()
        )));
    }
    l.zero(status, 4 * b)
}

/// The workspace bytes of `call` with `opts` on `real` (float32) input, on `ws`'s device with
/// `ws`'s input shapes.
pub fn workspace(call: &Call, real: bool, ws: &WsCtx, opts: &[(String, Meta)]) -> Result<Layout> {
    let (body, extra) = lookup(call.source, call.name)?;
    let l = Launch::new(&MODULE, ws.ordinal, 0)?;
    let e = extra(call, opts, &l, ws)?;
    let lay = layout(&l, ws.ordinal, call.shape, lifts(real, body), e)?;
    dev::fits(ws.ordinal, lay.bytes, call.name, "its options")?;
    Ok(lay)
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
    /// `int32 (B,)` for an op with status reasons ([`reasons`]), else 0.
    pub status: u64,
    /// `gpu_status.reserve`'s record the status folds into (`(0, 0, 0)`: none).
    pub record: status::Record,
}

/// Degrade the device batch `x` into `out` on `ordinal`'s `stream`, as [`crate::degrade::apply`] would.
pub fn apply(
    call: &Call,
    real: bool,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<()> {
    let (body, extra) = lookup(call.source, call.name)?;
    check_shape(call.shape)?;
    let draws = Draws::default();
    let (_, ctx) = context(call, opts, &draws, inputs)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let n = call.shape.iter().product::<usize>() * if real { 4 } else { 8 };
    l.check_extent(buffers.x, n, "x")?;
    l.check_extent(buffers.out, n, "out")?;
    l.check_extent(buffers.workspace.0, buffers.workspace.1, "workspace")?;
    let shapes = InputShapes::from(inputs);
    let ws = WsCtx {
        ordinal,
        inputs: &shapes,
    };
    let e = extra(call, opts, &l, &ws)?;
    let lay = layout(&l, ordinal, call.shape, lifts(real, body), e)?;
    if buffers.workspace.1 < lay.bytes {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the call needs {}",
            buffers.workspace.1, lay.bytes
        )));
    }
    arm_status(&l, call.source, call.name, call.shape[0], buffers.status)?;
    let dev = Dev {
        l,
        ordinal,
        shape: call.shape,
        ws: buffers.workspace.0,
        lay,
        status: buffers.status,
    };
    run(&dev, &ctx, call, body, real, opts, &buffers)?;
    status::fold(
        (ordinal, stream),
        (buffers.status, 0),
        call.shape[0],
        buffers.record,
    )
}

/// `body` on the call's buffers, through the lift and `|y|` of a real input where it needs them.
fn run(
    dev: &Dev,
    ctx: &crate::degrade::Ctx,
    call: &Call,
    body: Body,
    real: bool,
    opts: &[(String, Meta)],
    buffers: &Buffers,
) -> Result<()> {
    let lay = dev.lay;
    let n = dev.elems();
    match body {
        Body::Native(f) => return f(dev, ctx, opts, real, (buffers.x, buffers.out)),
        Body::Phys(f) => {
            let io = phys::Io {
                x: buffers.x,
                out: buffers.out,
                real,
            };
            if f(dev, ctx, opts, io)? == Outcome::Identity {
                dev.l
                    .copy(buffers.out, buffers.x, n * if real { 4 } else { 8 })?;
            }
            return Ok(());
        }
        Body::Complex(_) | Body::Twin(_) => {}
    }
    let (xc, oc) = if real {
        let (a, b) = (dev.at(lay.lift), dev.at(lay.lift_out));
        lift(dev, buffers.x, a)?;
        (a, b)
    } else {
        (buffers.x, buffers.out)
    };
    let outcome = match body {
        Body::Complex(f) => f(dev, ctx, opts, (xc, oc))?,
        Body::Twin(f) => {
            let stages: Vec<&str> = std::iter::once(call.name)
                .chain(call.chain.iter().copied())
                .collect();
            f(dev, ctx, &stages, opts, (xc, oc))?
        }
        Body::Native(_) | Body::Phys(_) => {
            return Err(Error::Value(
                "a native or field body has no complex outcome".into(),
            ));
        }
    };
    let bytes = n * if real { 4 } else { 8 };
    match (outcome, real) {
        (Outcome::Identity, _) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, false) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, true) => abs(dev, xc, buffers.out)?,
        (Outcome::Written | Outcome::Computed, true) => abs(dev, oc, buffers.out)?,
        (Outcome::Written, false) => {}
        (Outcome::Computed, false) => canon(dev, buffers.out)?,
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
    l.run("st_draws", grid_checked(n)?, BLOCK, &mut a)
}

/// The call seed's stream key of `(source, axis)` under `master_seed` (what [`draws`] takes).
pub fn stream_seed(source: Source, name: &str, master_seed: i128) -> Result<u64> {
    crate::degrade::axis_seed(source, name, master_seed)
}
