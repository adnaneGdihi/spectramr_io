//! Scanner twin on a CUDA device (`--features cuda`): launches of `scanner_twin.cu` on torch's
//! stream. torch owns every buffer (maps, plan tables, scratch and output); nothing is copied to
//! the host or synchronised here.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::scanner_twin::{Method, Plan};

pub(crate) static MODULE: Module = Module {
    name: "scanner_twin.cu",
    source: concat!(
        include_str!("runtime/rng.cu"),
        include_str!("scanner_twin.cu")
    ),
    kernels: &["st_signal", "st_readout", "st_encode", "st_noise"],
};

/// Small blocks: each thread of the sums loops over a whole row or column.
const BLOCK: u32 = 256;

/// Device addresses of the maps, in the order `st_signal` reads them.
#[derive(Clone, Copy)]
pub struct Maps {
    pub t1: u64,
    pub t2: u64,
    pub pd: u64,
    pub adc: u64,
    pub ppm: u64,
    pub b0: u64,
    pub b1: u64,
    /// `b_lines` float64 `(line, 6)` and the diffusion tensors `(6, cell)`; zeros for none.
    pub tensor: (u64, u64),
}

/// `S` `(cell, line)` and `status` `[spread bits, flags]` (zeroed by the caller).
pub fn signal(
    p: &Plan,
    (device, stream): (i32, u64),
    (reps, lines): (u64, u64),
    m: Maps,
    s: u64,
    status: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let mut a = [
        Arg::P(reps),
        Arg::P(lines),
        Arg::P(m.t1),
        Arg::P(m.t2),
        Arg::P(m.pd),
        Arg::P(m.adc),
        Arg::P(m.ppm),
        Arg::P(m.b0),
        Arg::P(m.b1),
        Arg::P(s),
        Arg::P(status),
        u(p.g.cells()),
        u(p.reps.len()),
        u(p.lines.len()),
        Arg::U(u32::from(p.g.adc_known)),
        Arg::D(p.te_s),
        Arg::P(m.tensor.0),
        Arg::P(m.tensor.1),
    ];
    l.run("st_signal", grid_checked(p.g.cells())?, BLOCK, &mut a)
}

/// The addresses of the k-space sums: `rows` int64 `(line,)`, `a` complex64 `(row, coil, nx)`
/// scratch and `out` complex64 `(coil, line, nx)`.
#[derive(Clone, Copy)]
pub struct Sums {
    pub s: u64,
    pub t2: u64,
    pub ppm: u64,
    pub b0: u64,
    pub coils: u64,
    pub rows: u64,
    pub a: u64,
    pub out: u64,
    /// `(3, cell)` float32 intravoxel spread, Hz; 0 for none.
    pub spread: u64,
}

/// The k-space of the `S` of [`signal`] by `method` (`Separable` or `Direct`).
pub fn kspace(
    p: &Plan,
    (device, stream): (i32, u64),
    method: Method,
    n_coils: usize,
    b: Sums,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let (h, w) = p.g.cells;
    let (ny, nx) = p.matrix;
    let nl = p.lines.len();
    let readout = |line: usize| -> Result<()> {
        let mut a = [
            Arg::P(b.s),
            Arg::P(b.t2),
            Arg::P(b.ppm),
            Arg::P(b.b0),
            Arg::P(b.coils),
            Arg::P(b.a),
            u(h),
            u(w),
            u(n_coils),
            u(nx),
            u(nl),
            u(line),
            u(p.os),
            Arg::D(p.dwell_s),
            Arg::D(p.g.field_t),
            Arg::P(b.spread),
        ];
        l.run("st_readout", grid_checked(h * n_coils * nx)?, BLOCK, &mut a)
    };
    let encode = |first: usize, count: usize| -> Result<()> {
        let mut a = [
            Arg::P(b.a),
            Arg::P(b.rows),
            Arg::P(b.out),
            u(h),
            u(n_coils),
            u(nx),
            u(ny),
            u(nl),
            u(first),
            u(count),
            u(p.os),
            Arg::D(p.scale()),
        ];
        l.run(
            "st_encode",
            grid_checked(n_coils * count * nx)?,
            BLOCK,
            &mut a,
        )
    };
    if method == Method::Separable {
        readout(p.reference)?;
        return encode(0, nl);
    }
    for line in 0..nl {
        readout(line)?;
        encode(line, 1)?;
    }
    Ok(())
}

/// Adds the noise of `seed` to `out`; the draws are the host's (`kernels/scanner_twin/noise.rs`).
pub fn noise(
    p: &Plan,
    (device, stream): (i32, u64),
    seed: u64,
    n_coils: usize,
    (rows, passes): (u64, u64),
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let (ny, nx) = p.matrix;
    let nl = p.lines.len();
    let mut a = [
        Arg::P(out),
        Arg::P(rows),
        Arg::P(passes),
        u(n_coils),
        u(nl),
        u(nx),
        u(ny),
        Arg::U(seed as u32),
        Arg::U((seed >> 32) as u32),
        Arg::F(p.noise_std as f32),
    ];
    l.run("st_noise", grid_checked(n_coils * nl * nx)?, BLOCK, &mut a)
}
