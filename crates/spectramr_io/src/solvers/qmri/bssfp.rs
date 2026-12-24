//! What `bssfp_planet` and `bssfp_oracle` share: the row, the checks and the solve.
//!
//! With the RF phase raised by `p_n` per TR, the steady state at the echo is
//! `S_n = c (1 - a e^{-i y}) / (1 - b cos y)`, `y = 2 pi f TR - p_n`, `a = E2`,
//! `b = E2 (1 - E1)(1 + cos A) / D`, `D = 1 - E1 cos A - E2^2 (E1 - cos A)`, and
//! `|c| = M0 e^{-TE/T2} (1 - E1) sin A / D`. A method finds `a, b` and `2 pi f TR`; the rest is
//! here and in `cpu_bssfp.rs`.

use super::b1::{NOISE_SIGMA, SIGNIFICANCE, positive, tail};
use super::cpu_bssfp;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::fit::{self, FIT, RESIDUAL, VALID, axis_array, axis_len, axis_values, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};

pub const MAX_CYCLES: usize = 64;

/// How `a`, `b` and the phase of a voxel are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Solver {
    /// The ellipse the samples lie on.
    Ellipse = 0,
    /// Three Fourier modes over the phase cycle.
    Modes = 1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cycles {
    pub solver: Solver,
    pub h_w: usize,
    pub n: usize,
    /// ms; `te` 0 leaves the decay to the echo in `m0`.
    pub tr: f64,
    pub te: f64,
    /// Nominal, radians.
    pub angle: f64,
    /// The T1 and T2 a voxel may have, ms.
    pub t1: [f64; 2],
    pub t2: [f64; 2],
    /// Of the relative residual, squared.
    pub limit: f64,
    /// Of the relative standard deviations of T1 and T2, squared.
    pub spread: f64,
    /// Noise variance per real channel.
    pub variance: f64,
    /// Energies noise exceeds with chance `significance`: of `n` images, and of `n` less a mean.
    pub power_min: f64,
    pub change_min: f64,
}

impl Cycles {
    /// `t1, t2, m0, b0, t1_sd, t2_sd, residual, valid`.
    pub const PLANES: usize = 8;

    /// The length of [`table`] of `n` images.
    pub fn table(n: usize) -> usize {
        2 * n + 5
    }
}

pub trait Bssfp: fit::Ops {
    /// Writes the planes of [`Cycles::PLANES`] of the series `y`, `(items, N, h, w)`; `table`
    /// holds [`table`], `b1` one plane per item or one shared.
    fn bssfp(
        &self,
        job: &Cycles,
        table: &Self::Table,
        b1: Option<&Self::Weights>,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

impl Bssfp for CpuSpace<'_> {
    fn bssfp(
        &self,
        job: &Cycles,
        table: &Vec<f64>,
        b1: Option<&CpuWeights>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        let b1 = b1.map(|b| b.get());
        cpu_bssfp::run(self, job, table, b1, y.get(), planes.get_mut()?)
    }
}

const fn number(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    value(name, Default::Number(default), doc)
}

/// What the two rows share.
pub(super) const BSSFP: SolverMeta = SolverMeta {
    tier: 3,
    signal_model: Some("bssfp"),
    coupled: &["phase_cycle"],
    arrays: &[
        axis_array(
            "phase_cycle",
            "deg",
            "The RF phase increment per TR of each image.",
        ),
        ArraySpec::real("b1", 2, "Achieved over nominal flip angle, (H, W).")
            .in_unit("ratio")
            .optional()
            .per_item(),
    ],
    outputs: &[
        map("t1", "ms"),
        map("t2", "ms"),
        map("m0", "as_input"),
        map("b0", "Hz"),
        map("t1_sd", "ms"),
        map("t2_sd", "ms"),
        RESIDUAL,
        VALID,
        OutputSpec {
            name: "alias_limit",
            real: true,
            unit: "Hz",
            dims: &[],
        },
    ],
    params: &[&[
        positive("tr", "Repetition time of every image, ms."),
        positive("flip_angle", "The nominal flip angle, degrees, below 180."),
        ParamSpec {
            name: "te",
            ty: Ty::Maybe(&Ty::Number),
            default: Default::None,
            must: Must::Above(0.0),
            doc: "Echo time, ms, to take the T2 decay out of m0; without it m0 includes the decay.",
        },
        number("t1_min", 10.0, "Smallest valid T1, ms."),
        number("t1_max", 10000.0, "Largest valid T1, ms."),
        number("t2_min", 1.0, "Smallest valid T2, ms."),
        number("t2_max", 5000.0, "Largest valid T2, ms."),
        number(
            "max_residual",
            0.1,
            "A voxel is valid only below this relative residual, noise aside.",
        ),
        number(
            "max_sd",
            0.3,
            "A voxel is valid only when noise_sigma leaves T1 and T2 relative standard deviations \
             below this.",
        ),
        NOISE_SIGMA,
        SIGNIFICANCE,
    ]],
    ..FIT
};

/// `least` images at most; the values of `phase_cycle` are looked at in [`run`].
pub(super) fn check(method: &str, least: usize, s: &Shape, p: &Params) -> Result<()> {
    axis_len(method, s, "phase_cycle", least)?;
    let g = s.coils.grid;
    let plane = |d: &[usize]| d[d.len() - 2..] == [g.h, g.w];
    let ordered = |lo, hi| Ok::<_, Error>(p.number(lo)? < p.number(hi)?);
    let ok = g.frames <= MAX_CYCLES
        && s.array("b1").is_none_or(plane)
        && ordered("t1_min", "t1_max")?
        && ordered("t2_min", "t2_max")?
        && p.number("flip_angle")? < 180.0
        && p.number("significance")? < 1.0;
    if !ok {
        return Err(Error::Value(format!(
            "{method}: needs at most {MAX_CYCLES} images, b1 of ({}, {}), t1_min < t1_max, \
             t2_min < t2_max, flip_angle < 180 and significance < 1; got {} images, b1 {:?} and \
             flip_angle {}",
            g.h,
            g.w,
            g.frames,
            s.array("b1"),
            p.number("flip_angle")?
        )));
    }
    Ok(())
}

/// `cos q_n`, `sin q_n`, `q_n = p_n - p_0`, `[u, v, w]` of the inverse of their 2 x 2 normal
/// matrix, and the cosine and sine of `p_0`.
pub(super) fn table(degrees: &[f64]) -> Vec<f64> {
    let from = |p: &f64| (p - degrees[0]).to_radians().sin_cos();
    let (sin, cos): (Vec<f64>, Vec<f64>) = degrees.iter().map(from).unzip();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (cc, cs, ss) = (dot(&cos, &cos), dot(&cos, &sin), dot(&sin, &sin));
    let det = cc * ss - cs * cs;
    let (s0, c0) = degrees[0].to_radians().sin_cos();
    let rest = vec![ss / det, -cs / det, cc / det, c0, s0];
    [cos, sin, rest].concat()
}

/// Refuses the phase increments, degrees, a method cannot take.
type Cyclic = fn(&[f64]) -> Result<()>;

/// Solves with `solver`; `cycles` checks the increments.
pub(super) fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    (name, solver, cycles): (&'static str, Solver, Cyclic),
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (n, hw) = (i.coils.grid.frames, i.coils.grid.plane());
    let degrees = axis_values(s, &i, (name, "phase_cycle"), (2, f64::NEG_INFINITY))?;
    degrees.as_deref().map(cycles).transpose()?;
    let table = s.table(Cycles::table(n), degrees.map(|d| table(&d)).as_deref())?;
    let (sigma, alpha) = (p.number("noise_sigma")?, p.number("significance")?);
    let variance = sigma * sigma;
    let job = Cycles {
        solver,
        h_w: hw,
        n,
        tr: p.number("tr")?,
        te: p.maybe("te")?.unwrap_or(0.0),
        angle: p.number("flip_angle")?.to_radians(),
        t1: [p.number("t1_min")?, p.number("t1_max")?],
        t2: [p.number("t2_min")?, p.number("t2_max")?],
        limit: p.number("max_residual")?.powi(2),
        spread: p.number("max_sd")?.powi(2),
        variance,
        power_min: 2.0 * tail(n, alpha) * variance,
        change_min: 2.0 * tail(n - 1, alpha) * variance,
    };
    let b1 = i.real("b1").map(|b| b.0);
    let mut planes = s.vector(Cycles::PLANES * hw)?;
    s.bssfp(&job, &table, b1, i.y.kspace()?, &mut planes)?;
    let (maps, limit) = out.split_at_mut(Cycles::PLANES);
    s.unstack(hw, &planes, maps)?;
    s.fill(500.0 / job.tr, &mut limit[0])?;
    rec.valid_share(s, &maps[7], hw)?;
    rec.done(s)
}
