//! Pipe-Menon density compensation on torch's device and stream: the plan of
//! `nufft::ops::build_plan` (cells and window weights), then `kernels/nufft/dcf.rs`'s fixed point
//! per prefix of the trajectory, all enqueued but one flag read after the plan build.

use crate::backend::cuda::nufft::{self, Arg, Launch, ops};
use crate::backend::cuda::runtime::rt::Module;
use crate::core::error::{Error, Result};
use crate::kernels::nufft::plan::Geometry;

const BLOCK: u32 = 256;

static MODULE: Module = Module {
    name: "nufft_dcf.cu",
    source: include_str!("dcf.cu"),
    kernels: &[
        "dcf_init",
        "dcf_spread",
        "dcf_update",
        "dcf_sum",
        "dcf_scale",
    ],
};

/// The caller's work buffer: the complex grid, then one float64 sum per prefix.
pub fn scratch_bytes(geo: &Geometry, prefixes: usize) -> usize {
    8 * geo.grid_len() + 8 * prefixes.max(1)
}

/// What one call solves; every pointer is a device address on the call's device.
pub struct Job<'a> {
    pub traj: u64,
    pub m: usize,
    pub lens: &'a [usize],
    pub iterations: usize,
    pub normalise: bool,
    pub plan: u64,
    pub scratch: u64,
    pub out: u64,
}

fn blocks(n: usize) -> u32 {
    n.div_ceil(BLOCK as usize) as u32
}

/// Weights of each prefix `[..lens[t]]` into `out` `(T, M)` float32 (zero past the prefix).
/// `plan` holds `ops::Layout::new(geo, m).bytes`, `scratch` [`scratch_bytes`]. Refuses a sample
/// outside `[-pi, pi]` or non-finite, as the CPU plan does, after waiting for the plan build.
pub fn prefix_dcf(device: i32, stream: u64, geo: &Geometry, job: &Job<'_>) -> Result<()> {
    let m = job.m;
    if let Some(&l) = job.lens.iter().find(|&&l| l == 0 || l > m) {
        return Err(Error::Value(format!(
            "NUFFT density compensation: prefix length {l} outside 1..={m}"
        )));
    }
    let build = nufft::launch(device, stream)?;
    let lay = ops::build_plan(&build, geo, job.traj, m, job.plan)?;
    let bad = build.read::<u32>(job.plan + lay.flag as u64, 1)?[0];
    if bad > 0 {
        return Err(Error::Value(format!(
            "NUFFT trajectory: {bad} samples are non-finite or outside [-pi, pi]"
        )));
    }
    let l = Launch::new(&MODULE, device, stream)?;
    let u = |v: usize| Arg::U(v as u32);
    let p = |o: usize| Arg::P(job.plan + o as u64);
    let (n0, n1) = geo.image;
    let (k0, k1) = geo.grid;
    let j = geo.window.width;
    let (e0, e1) = (usize::from(n0 % 2 == 0), usize::from(n1 % 2 == 0));
    let grid = job.scratch;
    let sums = grid + 8 * geo.grid_len() as u64;
    // The arguments both solver kernels start with, up to the plan's cells and weights.
    let head = |len: usize| {
        vec![
            Arg::P(job.traj),
            u(m),
            u(len),
            u(k0),
            u(k1),
            u(j),
            u(e0),
            u(e1),
            p(lay.base),
            p(lay.w0),
            p(lay.w1),
        ]
    };
    for (t, &len) in job.lens.iter().enumerate() {
        let row = job.out + 4 * (t * m) as u64;
        l.run(
            "dcf_init",
            (blocks(m), 1),
            BLOCK,
            &mut [Arg::P(row), u(m), u(len)],
        )?;
        for _ in 0..job.iterations {
            l.zero(grid, 8 * geo.grid_len())?;
            let mut a = head(len);
            a.extend([Arg::P(row), Arg::P(grid)]);
            l.run("dcf_spread", (blocks(len), 1), BLOCK, &mut a)?;
            let mut a = head(len);
            a.extend([Arg::P(grid), Arg::P(row)]);
            l.run("dcf_update", (blocks(len), 1), BLOCK, &mut a)?;
        }
        if job.normalise {
            let s = sums + 8 * t as u64;
            l.zero(s, 8)?;
            l.run(
                "dcf_sum",
                (blocks(len).min(1024), 1),
                BLOCK,
                &mut [Arg::P(row), u(len), Arg::P(s)],
            )?;
            l.run(
                "dcf_scale",
                (blocks(len), 1),
                BLOCK,
                &mut [Arg::P(row), u(len), Arg::P(s)],
            )?;
        }
    }
    Ok(())
}
