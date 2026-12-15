//! Trajectories and analytic densities built on the device (`--features cuda`): the radial,
//! spiral and EPI coordinates of `masks::traj` written straight into torch's buffers, bit for bit
//! the host's, with no host build and no upload. `traj.cu` repeats the host's float32 operation
//! order with explicit-rounding intrinsics; `sin`/`cos` are `runtime/sincos.cu`, the host's
//! `kernels::math::sincos`.
//!
//! Peak device memory is the two outputs; the first two floats of the coordinate buffer hold the
//! density's scalars until the coordinates overwrite them (stream order, no extra scratch). The
//! density's serial row sum runs on one thread (`per` steps), the one non-parallel stage.

use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::masks::traj::{SpiralShape, golden_step_f32, spiral_golden_step};

pub(crate) static MODULE: Module = Module {
    name: "traj.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/sincos.cu"),
        include_str!("traj.cu")
    ),
    kernels: &["traj_dcf_scalars", "traj_dcf", "traj_coords"],
};

/// `rt_sincos` takes the device's own libm at this magnitude, where the host's differs.
const SINCOS_LIMIT: f64 = 524_288.0;

/// What to build; the fields are those of `masks::traj::{radial, spiral, epi}`.
#[derive(Clone, Copy, Debug)]
pub enum Request {
    Radial {
        per: usize,
        spokes: usize,
        golden: bool,
    },
    Spiral {
        arms: usize,
        turns: f64,
        per: usize,
        golden: bool,
    },
    Epi {
        h: usize,
        w: usize,
        accel: usize,
    },
}

impl Request {
    /// The samples `N`, refusing a request the device cannot reproduce bitwise.
    pub fn samples(&self) -> Result<usize> {
        let (per, lines) = match *self {
            Request::Radial { per, spokes, .. } => (per, spokes),
            Request::Spiral { per, arms, .. } => (per, arms),
            Request::Epi { h, w, accel } if accel >= 1 => (w, h / accel),
            Request::Epi { .. } => (0, 0),
        };
        if per == 0 || lines == 0 || (matches!(self, Request::Spiral { .. }) && per < 2) {
            return Err(Error::Value(format!(
                "device trajectory of {lines} lines x {per} samples"
            )));
        }
        let n = per
            .checked_mul(lines)
            .ok_or_else(|| Error::Value("trajectory size overflows".into()))?;
        let angle = match *self {
            Request::Radial {
                golden: true,
                spokes,
                ..
            } => f64::from(golden_step_f32()) * spokes as f64,
            Request::Spiral {
                turns,
                arms,
                golden,
                ..
            } => {
                let turn = 2.0 * std::f64::consts::PI * (turns.abs() + 1.0);
                turn + if golden {
                    spiral_golden_step() * arms as f64
                } else {
                    7.0
                }
            }
            _ => 0.0,
        };
        if angle >= SINCOS_LIMIT - 1.0 {
            return Err(Error::Value(format!(
                "device trajectory reaches {angle:.0} rad; beyond 2^19 rad the device sin/cos is \
                 not the host's, so build it on the host"
            )));
        }
        Ok(n)
    }
}

fn blocks(n: usize) -> (u32, u32) {
    (n.div_ceil(BLOCK as usize) as u32, 1)
}

/// The kernel arguments of a request: the kind (0 radial, 1 spiral, 2 EPI), `lines x per`
/// samples and the spiral's shape (the density shape of a non-spiral is `SpiralShape::new(2)`).
pub(crate) struct Geometry {
    pub kind: u32,
    pub golden: bool,
    pub per: usize,
    pub lines: usize,
    pub turns: f32,
    pub shape: SpiralShape,
    pub n: usize,
}

impl Request {
    pub(crate) fn geometry(&self) -> Result<Geometry> {
        let n = self.samples()?;
        let (kind, golden, per, lines, turns) = match *self {
            Request::Radial {
                per,
                spokes,
                golden,
            } => (0u32, golden, per, spokes, 0.0f32),
            Request::Spiral {
                arms,
                turns,
                per,
                golden,
            } => (1, golden, per, arms, turns as f32),
            Request::Epi { h, w, accel } => (2, false, w, h / accel, 0.0),
        };
        let shape = SpiralShape::new(if kind == 1 { per } else { 2 });
        Ok(Geometry {
            kind,
            golden,
            per,
            lines,
            turns,
            shape,
            n,
        })
    }
}

/// `req`'s `(2, N)` float32 coordinates (kx then ky) into the device buffer `traj`, its `(N,)`
/// density into `dcf` (ones for EPI), on `stream`; both are torch's, sized from [`Request::samples`].
pub fn build(device: i32, stream: u64, req: &Request, traj: u64, dcf: u64) -> Result<()> {
    let Geometry {
        kind,
        golden,
        per,
        lines,
        turns,
        shape: s,
        n,
    } = req.geometry()?;
    let l = Launch::new(&MODULE, device, stream)?;
    let shape = |a: &mut Vec<Arg>| {
        a.extend([Arg::F(s.tt), Arg::F(s.half), Arg::F(s.lin), Arg::F(s.one_m)]);
    };
    let (kx, ky) = (traj, traj + 4 * n as u64);
    if kind < 2 {
        let mut a = vec![Arg::U(kind), Arg::L(per as u64), Arg::L(lines as u64)];
        shape(&mut a);
        a.push(Arg::P(kx));
        l.run("traj_dcf_scalars", (1, 1), 1, &mut a)?;
    }
    let mut a = vec![Arg::U(kind), Arg::L(per as u64), Arg::L(n as u64)];
    shape(&mut a);
    a.extend([Arg::P(kx), Arg::P(dcf)]);
    l.run("traj_dcf", blocks(n), BLOCK, &mut a)?;
    let mut a = vec![
        Arg::U(kind),
        Arg::U(u32::from(golden)),
        Arg::L(per as u64),
        Arg::L(lines as u64),
        Arg::L(n as u64),
        Arg::F(golden_step_f32()),
        Arg::D(spiral_golden_step()),
        Arg::F(turns),
    ];
    shape(&mut a);
    a.extend([Arg::P(kx), Arg::P(ky)]);
    l.run("traj_coords", blocks(n), BLOCK, &mut a)
}
