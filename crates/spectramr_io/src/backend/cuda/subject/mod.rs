//! The CUDA launcher of the Subject-level stages (`transforms::device`): a batch dict of device
//! tensors in, the description's named outputs out. torch owns every input, output, the status
//! vector, the workspace and the stream; this enqueues NVRTC kernels on that stream and never
//! synchronises, allocates or copies to the host (host tables go through pinned staging).
//!
//! A single-output stage transform is the degenerate case: its description reads and writes
//! `image`, and the launch is `backend::cuda::transforms::apply` on the `(B, C, X, Y, Z)` view of
//! the image (a 2-D `(B, C, X, Y)` image runs as `Z = 1`). A stage with no CUDA body raises
//! naming it; nothing falls back to the host.

mod acquired;
mod alias;
mod b0;
mod b0_distortion;
mod b1;
mod check;
pub use check::Extents;
mod checks;
mod coil;
pub(super) mod coils;
mod copy;
mod crop_pad;
pub(crate) mod crop_pad_stat;
mod degrade;
mod degrade_items;
mod echoes;
mod fft_heads;
pub(crate) mod foreground;
mod graph;
mod homomorphic;
mod hu;
mod joint;
mod kept;
mod kernels;
mod kspace_norm;
mod launch;
mod layout;
mod marker;
mod meta_task;
mod mrf;
mod noise_gate;
mod non_cartesian;
mod nufft_recon;
mod operator;
mod ops;
#[cfg(feature = "parity")]
mod piece;
mod pmask;
#[cfg(feature = "parity")]
mod probe;
mod rep;
mod rep_estimate;
mod rep_nex;
mod rep_shift;
#[cfg_attr(not(feature = "parity"), allow(dead_code))]
mod resample;
mod resample_ref;
mod resolution;
mod scale;
mod sfc_keys;
pub(crate) mod sim;
mod sim2rank;
mod single_call;
mod slice_profile;
mod smart;
mod truncation;
mod twin;
mod ulf;
mod undersample;

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::backend::cuda::status;
use crate::backend::cuda::transforms as single;
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};
use kernels::KERNELS;
use ops::OPS;
use single_call::{single_call, single_plan};

pub(crate) static MODULE: Module = Module {
    name: "subject.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("../runtime/half.cuh"),
        include_str!("../runtime/interp.cuh"),
        include_str!("acquired.cu"),
        include_str!("rep.cu"),
        include_str!("crop_pad.cu"),
        include_str!("scale.cu"),
        include_str!("layout.cu"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("../runtime/powpos.cu"),
        include_str!("coil.cu"),
        include_str!("noise_gate.cu"),
        include_str!("kept.cu"),
        include_str!("truncation.cu"),
        include_str!("copy.cu"),
        include_str!("checks.cu"),
        include_str!("rep_nex.cu"),
        include_str!("rep_shift.cu"),
        include_str!("echoes.cu"),
        include_str!("rep_estimate.cu"),
        include_str!("fft_heads.cu"),
        include_str!("b0.cu"),
        include_str!("marker.cu"),
        include_str!("homomorphic.cu"),
        include_str!("smart.cu"),
        include_str!("graph.cu"),
        include_str!("../runtime/grid_tap.cu"),
        include_str!("joint.cu"),
        include_str!("operator.cu"),
        include_str!("undersample.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("kspace_norm.cu"),
        include_str!("probe.cu"),
        include_str!("../runtime/acos.cu"),
        include_str!("b1.cu"),
        include_str!("pmask.cu"),
        include_str!("sfc_keys.cu")
    ),
    kernels: KERNELS,
};

use crate::backend::cuda::runtime::common::BLOCK;

/// The caller's device buffers, in the plan's `reads` / `outputs` order.
pub struct Buffers<'a> {
    pub inputs: &'a [u64],
    pub outputs: &'a [u64],
    /// `int32 (B,)` when the plan reports a status, else 0; the item's two `float64` aux slots
    /// follow it (see [`Buffers::aux`]).
    pub status: u64,
    pub workspace: (u64, usize),
    /// The device status record `int32 [5]` with this call's `(op, call)` ids, or 0: one kernel
    /// folds `status` into it after the stage.
    pub record: status::Record,
    /// The binding's tensors' extents; `None` for a stage's internal sub-buffers.
    pub extents: Option<Extents<'a>>,
}

impl Buffers<'_> {
    /// `float64 (B, 2)` aux slots beside the `b` status codes (from byte `8 ceil(b / 2)`, the
    /// caller's one allocation), read on the host only when a code is nonzero; 0 without a status.
    pub fn aux(&self, b: usize) -> u64 {
        status::aux_of(self.status, b)
    }
}

/// A multi-output stage's workspace bytes and launch.
/// What a stage's workspace sizing may read beyond its plan and call. Fields are appended, never
/// reordered, so a new need does not touch every row.
pub struct SizeCtx {
    pub ordinal: i32,
}

type Bytes = fn(&Plan, &Call, &SizeCtx) -> Result<usize>;
type Run = fn(&Dev, &Plan, &Call, &Buffers) -> Result<()>;

/// Every stage name the CUDA backend runs: the multi-output stages, then the single-output
/// stage transforms.
pub fn names() -> Vec<&'static str> {
    let mut v: Vec<&str> = OPS.iter().map(|o| o.0).collect();
    v.extend(
        single::names()
            .into_iter()
            .filter(|n| !v.contains(n))
            .collect::<Vec<_>>(),
    );
    v
}

/// `call`'s plan and workspace bytes on device `ordinal`.
pub fn plan(call: &Call, ordinal: i32) -> Result<(Plan, usize)> {
    if let Some(p) = device::describe(call)? {
        let (_, bytes, _) = lookup(call.name)?;
        let n = bytes(&p, call, &SizeCtx { ordinal })?;
        return Ok((p, n));
    }
    let p = single_plan(call)?;
    let c = single_call(call)?;
    Ok((p, single::workspace(&c.call(), ordinal)?.bytes))
}

/// The workspace bytes of a plan made outside [`plan`] (the raw coil maps').
pub fn bytes_of(p: &Plan, call: &Call, ordinal: i32) -> Result<usize> {
    lookup(call.name)?.1(p, call, &SizeCtx { ordinal })
}

#[cfg(feature = "parity")]
pub use piece::{apply_piece, plan_piece};
#[cfg(feature = "parity")]
pub use probe::{PROBES, probe};

/// Run `call` on `ordinal`'s `stream` into the caller's buffers, with the plan and workspace
/// bytes [`plan`] gave for it (planned once per call).
pub fn apply(call: &Call, at: (i32, u64), bufs: &Buffers, planned: (&Plan, usize)) -> Result<()> {
    let body = lookup(call.name).ok().map(|o| o.2);
    launch::launch(call, at, bufs, planned, body)
}

fn lookup(name: &str) -> Result<(&'static str, Bytes, Run)> {
    OPS.iter()
        .find(|o| o.0 == name)
        .copied()
        .ok_or_else(|| unsupported(name))
}

fn unsupported(name: &str) -> Error {
    Error::Unsupported(format!(
        "{name} has no CUDA path; the CUDA backend runs {:?} (a CUDA tensor never falls back \
         to the host)",
        names()
    ))
}

/// The launch context of one multi-output call.
pub(super) struct Dev {
    pub l: Launch,
    pub ws: u64,
    pub ordinal: i32,
}

impl Dev {
    pub fn at(&self, offset: usize) -> u64 {
        self.ws + offset as u64
    }

    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        self.l.run(name, grid_checked(n)?, BLOCK, args)
    }
}

pub(super) use crate::backend::cuda::runtime::common::{aligned, grid_checked, u};
