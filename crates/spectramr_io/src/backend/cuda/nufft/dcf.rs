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
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("dcf.cu")
    ),
    kernels: &[
        "dcf_init",
        "dcf_tap_weights",
        "dcf_pack",
        "dcf_combine",
        "dcf_update",
        "dcf_sum",
        "dcf_scale",
    ],
};

/// The caller's work buffer for `m` samples: four complex grids, the packed samples, the four
/// cos/sin tap-weight arrays, then one float64 sum per prefix.
pub fn scratch_bytes(geo: &Geometry, m: usize, prefixes: usize) -> usize {
    32 * geo.grid_len() + 8 * m + 16 * m * geo.window.width + 8 * prefixes.max(1)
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
/// `plan` holds `ops::Layout::new(geo, m).bytes`, `scratch` [`scratch_bytes`]. The scatter is the
/// plan's sorted one, so repeated calls give identical bytes. Refuses a sample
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
    let cells = geo.grid_len();
    let phi = |n: usize, k: usize| {
        if n.is_multiple_of(2) {
            std::f64::consts::PI / k as f64
        } else {
            0.0
        }
    };
    let (phi0, phi1) = (phi(n0, k0), phi(n1, k1));
    let (e0, e1) = (
        usize::from(n0.is_multiple_of(2)),
        usize::from(n1.is_multiple_of(2)),
    );
    let g: Vec<u64> = (0..4)
        .map(|i| job.scratch + (8 * cells * i) as u64)
        .collect();
    let y = job.scratch + (32 * cells) as u64;
    let wts = y + (8 * m) as u64;
    let w = |i: usize| wts + (4 * m * j * i) as u64;
    let sums = wts + (16 * m * j) as u64;
    let planned = ops::Planned {
        geo,
        m,
        plan: job.plan,
        lay,
    };
    let (pw0, pw1) = (job.plan + lay.w0 as u64, job.plan + lay.w1 as u64);
    for (src, phi_a, dst) in [(pw0, phi0, (w(0), w(1))), (pw1, phi1, (w(2), w(3)))] {
        let mut a = [
            Arg::P(src),
            u(m * j),
            u(j),
            Arg::D(phi_a),
            Arg::P(dst.0),
            Arg::P(dst.1),
        ];
        l.run("dcf_tap_weights", (blocks(m * j), 1), BLOCK, &mut a)?;
    }
    // (cos, cos), (sin, sin), (cos, sin), (sin, cos): the parts of exp(i phi0 a) exp(i phi1 b).
    let pairs = [(0, 2), (1, 3), (0, 3), (1, 2)];
    for (t, &len) in job.lens.iter().enumerate() {
        let row = job.out + 4 * (t * m) as u64;
        l.run(
            "dcf_init",
            (blocks(m), 1),
            BLOCK,
            &mut [Arg::P(row), u(m), u(len)],
        )?;
        for _ in 0..job.iterations {
            let mut a = [
                Arg::P(job.traj),
                u(m),
                u(k0),
                u(k1),
                u(j),
                Arg::D(phi0),
                Arg::D(phi1),
                Arg::P(row),
                Arg::P(y),
            ];
            l.run("dcf_pack", (blocks(m), 1), BLOCK, &mut a)?;
            for (gi, &(a0, a1)) in g.iter().zip(&pairs) {
                planned.spread_sorted_with(&build, y, 0, (w(a0), w(a1)), *gi, 1)?;
            }
            let mut a = [
                Arg::P(g[0]),
                Arg::P(g[1]),
                Arg::P(g[2]),
                Arg::P(g[3]),
                u(cells),
            ];
            l.run("dcf_combine", (blocks(cells), 1), BLOCK, &mut a)?;
            let mut a = vec![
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
                Arg::P(g[0]),
                Arg::P(row),
            ];
            l.run("dcf_update", (blocks(len), 1), BLOCK, &mut a)?;
        }
        if job.normalise {
            let s = sums + 8 * t as u64;
            l.run(
                "dcf_sum",
                (1, 1),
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
