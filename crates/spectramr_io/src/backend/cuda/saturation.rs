//! Launch of the saturation-transfer kernel: `kernels/saturation` cell by cell on torch's stream,
//! in chunks whose matrices fit a bounded scratch.

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::kernels::saturation::{ORDERS, Spec};

pub(crate) static MODULE: Module = Module {
    name: "saturation.cu",
    source: concat!(
        include_str!("saturation_matrix.cu"),
        include_str!("saturation_action.cu"),
        include_str!("saturation.cu")
    ),
    kernels: &["sa_prepare"],
};

/// Apart from [`MODULE`], so that a process compiles only the one its trains need.
pub(crate) static TEAM: Module = Module {
    name: "saturation_team.cu",
    source: concat!(
        include_str!("saturation_matrix.cu"),
        include_str!("saturation_team.cu")
    ),
    kernels: &["sa_team_2", "sa_team_4", "sa_team_7", "sa_team_8"],
};

/// Matrices of a thread of `sa_prepare`.
const KEPT: usize = 11;
/// Bytes the matrices of one launch may take.
const SCRATCH: usize = 256 << 20;

/// The kernel for trains solved as one matrix, and its threads per block: at least one per tile of a
/// product. Only one shaped pulse is cheaper acting on the state: the matrix of a second is a product.
fn team(spec: &Spec) -> Option<(&'static str, u32)> {
    if spec.pulse.len() > 1 && spec.pulses == 1 {
        return None;
    }
    Some(match spec.solutes.len() {
        0..=2 => ("sa_team_2", 64),
        3..=4 => ("sa_team_4", 96),
        5..=7 => ("sa_team_7", 192),
        _ => ("sa_team_8", 256),
    })
}

/// `(cells per launch, float64 values of the scratch)`.
pub fn chunk(spec: &Spec, cells: usize) -> (usize, usize) {
    let s = spec.solutes.len();
    if team(spec).is_some() {
        return (cells, 1);
    }
    let each = KEPT * (s + 3) * (s + 3) + ORDERS;
    let block = BLOCK as usize;
    let most = SCRATCH / (8 * each) / block * block;
    let width = cells.div_ceil(block).saturating_mul(block).min(most);
    (width, width * each)
}

/// Device pointers; `spec` is [`Spec::flat`], `pools` `(rows, cell)`, `out` `(image, cell)`.
pub struct Buffers {
    pub spec: u64,
    pub t1_ms: u64,
    pub t2_ms: u64,
    pub pd: u64,
    pub ppm: u64,
    pub b0_hz: u64,
    pub b1: u64,
    pub pools: u64,
    pub scratch: u64,
    pub out: u64,
    /// One int32, zeroed: the bits of `kernels::saturation::refusal`.
    pub status: u64,
}

pub fn prepare((device, stream): (i32, u64), spec: &Spec, cells: usize, b: &Buffers) -> Result<()> {
    if let Some((kernel, threads)) = team(spec) {
        let blocks = u32::try_from(cells)
            .map_err(|_| Error::Unsupported(format!("{cells} cells exceed one launch")))?;
        let mut args = [
            Arg::P(b.spec),
            Arg::P(b.t1_ms),
            Arg::P(b.t2_ms),
            Arg::P(b.pd),
            Arg::P(b.ppm),
            Arg::P(b.b0_hz),
            Arg::P(b.b1),
            Arg::P(b.pools),
            Arg::P(b.out),
            Arg::P(b.status),
            u(cells),
        ];
        let l = Launch::new(&TEAM, device, stream)?;
        return l.run(kernel, (blocks, 1), threads, &mut args);
    }
    let l = Launch::new(&MODULE, device, stream)?;
    let (width, _) = chunk(spec, cells);
    for first in (0..cells).step_by(width.max(1)) {
        let mut args = [
            Arg::P(b.spec),
            Arg::P(b.t1_ms),
            Arg::P(b.t2_ms),
            Arg::P(b.pd),
            Arg::P(b.ppm),
            Arg::P(b.b0_hz),
            Arg::P(b.b1),
            Arg::P(b.pools),
            Arg::P(b.scratch),
            Arg::P(b.out),
            Arg::P(b.status),
            u(cells),
            u(first),
            u(width),
        ];
        l.run("sa_prepare", grid_checked(width)?, BLOCK, &mut args)?;
    }
    Ok(())
}
