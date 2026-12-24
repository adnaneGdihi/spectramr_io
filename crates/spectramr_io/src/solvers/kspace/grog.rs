//! `grog`: GRAPPA operator gridding. The unit-shift operators `Gh`, `Gw` (coils x coils) are fitted
//! on a Cartesian calibration block; a sample at a fraction `-d` of a grid point is moved onto it
//! by `Gh^dh Gw^dw` and the samples of a point are averaged.

use super::super::algo::Algorithm;
use super::super::check::Shape;
use super::super::meta::*;
use super::super::noncart::{TRAJECTORY, held, refuse_trajectory};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{C32, Space};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::try_for_each_run;
use crate::kernels::linalg::{C64, eig::eig, inv::invert};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record};

/// The most coils of the fixed-size device kernel.
pub const MAX_COILS: usize = 32;

/// The smallest `|eigenvalue|` over the largest of a unit shift that is still raised to a power.
const SPAN: f64 = 1e-3;

/// The largest `||V|| ||V^-1|| / coils` of its unit eigenvectors: past it they are close to
/// parallel, as where the shift has no eigendecomposition, and the powers lose their digits.
const CONDITION: f64 = 1e3;

/// The sizes of a call, known without its values.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub coils: usize,
    /// Samples per coil.
    pub m: usize,
    pub plane: (usize, usize),
    /// Trajectories given: 1 or the items.
    pub patterns: usize,
    /// Calibration blocks given: 1 or the items.
    pub fits: usize,
}

impl Sizes {
    /// Elements of one item's operators: `Bw`, `Bh Aw`, `Ah` and the two logarithms.
    pub fn operators(&self) -> usize {
        self.coils * (3 * self.coils + 2)
    }
}

/// What the host derives from the calibration and the trajectory.
#[derive(Default)]
pub struct Plan {
    /// `(patterns, hw + 1)`: the samples of each cell are `order[offsets[cell]..offsets[cell + 1]]`.
    pub offsets: Vec<u32>,
    /// `(patterns, m)`.
    pub order: Vec<u32>,
    /// `(patterns, m)`: `(dh, dw)`, the cell minus the sample.
    pub shifts: Vec<C32>,
    /// `(fits, operators)`.
    pub operators: Vec<C32>,
}

/// The backend's part.
pub trait Ops: Space {
    /// The calibration and the trajectory on the host; `None` while measuring.
    fn grog_host(
        &self,
        calibration: &Self::Vector,
        trajectory: &Self::Weights,
    ) -> Result<Option<(Vec<C32>, Vec<f32>)>>;

    /// The host threads the fit may use.
    fn grog_threads(&self) -> usize;

    /// `out (items, coils, hw)` and `counts (items, hw)`; `plan` is `None` while measuring.
    fn grog(
        &self,
        sizes: &Sizes,
        plan: Option<&Plan>,
        y: &Self::Vector,
        out: &mut Self::Vector,
        counts: &mut Self::Vector,
    ) -> Result<()>;
}

/// The cells, their samples and the fractions of one trajectory `(2, m)` in radians per voxel.
fn bins(traj: &[f32], (h, w): (usize, usize), plan: &mut Plan) -> Result<()> {
    let m = traj.len() / 2;
    let mut cell = Vec::with_capacity(m);
    for s in 0..m {
        let mut at = [0usize; 2];
        let mut d = [0f32; 2];
        for (axis, n) in [h, w].into_iter().enumerate() {
            let k = f64::from(traj[axis * m + s]) * n as f64 / std::f64::consts::TAU;
            if !k.is_finite() {
                return Err(Error::Value(
                    "grog: a trajectory point is not finite".into(),
                ));
            }
            let near = k.round();
            d[axis] = (near - k) as f32;
            // The DFT's k-space is periodic.
            at[axis] = (near as i64 + (n / 2) as i64).rem_euclid(n as i64) as usize;
        }
        cell.push(at[0] * w + at[1]);
        plan.shifts.push(C32::new(d[0], d[1]));
    }
    let start = plan.offsets.len();
    plan.offsets.resize(start + h * w + 1, 0);
    let offsets = &mut plan.offsets[start..];
    cell.iter().for_each(|&c| offsets[c + 1] += 1);
    (0..h * w).for_each(|c| offsets[c + 1] += offsets[c]);
    let mut next = offsets.to_vec();
    let at = plan.order.len();
    plan.order.resize(at + m, 0);
    for (s, &c) in cell.iter().enumerate() {
        plan.order[at + next[c] as usize] = s as u32;
        next[c] += 1;
    }
    Ok(())
}

/// The eigenvectors `a`, their inverse and the principal `ln` of the eigenvalues (a phase within
/// `(-pi, pi]` per sample) of the operator that shifts the
/// block `cal (c, h, w)` by one sample: `cal[:, p + step] = G cal[:, p]`.
fn shift_operator(
    cal: &[C64],
    c: usize,
    (h, w): (usize, usize),
    (dh, dw): (usize, usize),
    lam: f64,
) -> Result<(Vec<C64>, Vec<C64>, Vec<C64>)> {
    let zero = C64::new(0.0, 0.0);
    let (mut ss, mut ts) = (vec![zero; c * c], vec![zero; c * c]);
    for r in 0..h - dh {
        for k in 0..w - dw {
            let (from, to) = (r * w + k, (r + dh) * w + k + dw);
            for i in 0..c {
                let (s, t) = (cal[i * h * w + from], cal[i * h * w + to]);
                for j in 0..c {
                    let back = cal[j * h * w + from].conj();
                    ss[i * c + j] += s * back;
                    ts[i * c + j] += t * back;
                }
            }
        }
    }
    let ridge = lam * (0..c).map(|i| ss[i * c + i].re).sum::<f64>() / c as f64;
    (0..c).for_each(|i| ss[i * c + i] += ridge);
    let mut inverse = vec![zero; c * c];
    invert(&ss, c, &mut inverse)?;
    let g = product(&ts, &inverse, c);
    let (mut values, mut a) = (vec![zero; c], vec![zero; c * c]);
    eig(&g, c, &mut values, &mut a)?;
    let largest = values.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if values.iter().any(|v| v.norm() <= SPAN * largest) {
        return Err(Error::Value(
            "a unit shift is singular: the calibration does not span the coils".into(),
        ));
    }
    let mut b = vec![zero; c * c];
    invert(&a, c, &mut b)?;
    let norm = |m: &[C64]| m.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let condition = norm(&a) * norm(&b) / c as f64;
    if condition > CONDITION {
        return Err(Error::Value(format!(
            "a unit shift has nearly parallel eigenvectors (condition {condition:.0e}): its \
             fractional powers are not reliable"
        )));
    }
    Ok((a, b, values.iter().map(|v| v.ln()).collect()))
}

fn product(x: &[C64], y: &[C64], n: usize) -> Vec<C64> {
    (0..n * n)
        .map(|k| (0..n).map(|l| x[(k / n) * n + l] * y[l * n + k % n]).sum())
        .collect()
}

/// One block's `Bw`, `Bh Aw`, `Ah`, `ln w` and `ln h` into `out`.
fn operators(cal: &[C32], block: (usize, usize), lam: f64, out: &mut [C32]) -> Result<()> {
    let c = cal.len() / (block.0 * block.1);
    let cal: Vec<C64> = (cal.iter())
        .map(|v| C64::new(f64::from(v.re), f64::from(v.im)))
        .collect();
    let (ah, bh, lh) = shift_operator(&cal, c, block, (1, 0), lam)?;
    let (aw, bw, lw) = shift_operator(&cal, c, block, (0, 1), lam)?;
    let middle = product(&bh, &aw, c);
    let all = [bw, middle, ah, lw, lh];
    let fitted = all.iter().flatten();
    out.iter_mut()
        .zip(fitted)
        .for_each(|(o, v)| *o = C32::new(v.re as f32, v.im as f32));
    Ok(())
}

const PARAMS: &[ParamSpec] = &[ParamSpec {
    name: "lam",
    ty: Ty::Number,
    default: Default::Number(1e-6),
    must: Must::AtLeast(0.0),
    doc: "The ridge of the fit, lam tr(S S^H) / coils.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "grog",
    doc: "GRAPPA operator gridding: moves every sample off the grid to its nearest grid point with \
          powers of the unit-shift GRAPPA operators of a Cartesian calibration block, and averages. \
          Returns gridded coil k-space and the samples counted into each point. The powers take the \
          phase of each eigenvalue within (-pi, pi] per sample.",
    citation: "Seiberlich et al., Magn Reson Med 58:1257 (2007); 59:930 (2008)",
    family: Family::KspaceInterp,
    algorithm: Algorithm::ADJOINT,
    operator: "grappa_operators",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::NonCartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "gridding only: points without a sample stay 0",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[],
    optional: &[],
    arrays: &[
        TRAJECTORY,
        ArraySpec::complex(
            "calibration",
            3,
            "(C, h, w): a fully sampled Cartesian block on the grid of the output",
        )
        .per_item(),
    ],
    outputs: &[
        super::KSPACE,
        OutputSpec {
            name: "counts",
            real: true,
            unit: "samples",
            dims: &[Dim::Plane],
        },
    ],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    refuse_trajectory("grog", s)?;
    let c = s.coils.coils;
    if c > MAX_COILS {
        return Err(Error::Value(format!(
            "grog: {c} coils, at most {MAX_COILS}; compress them first"
        )));
    }
    match s.array("calibration") {
        // Both fits need at least as many pairs as coils.
        Some(&[_, coils, h, w]) if coils == c && h > 1 && w > 1 && (h - 1).min(w - 1) > 0 => {
            if (h - 1) * w < c || h * (w - 1) < c {
                return Err(Error::Value(format!(
                    "grog: a {h} x {w} calibration block has fewer shift pairs than {c} coils"
                )));
            }
            Ok(())
        }
        got => Err(Error::Value(format!(
            "grog: calibration must be ({c}, h, w) per item with h, w at least 2, got {got:?}"
        ))),
    }
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let [kspace, counts] = out else {
        return Err(Error::Runtime("grog: two outputs".into()));
    };
    let c = i.coils;
    let coils = c.coils;
    let (traj, patterns, dims) = held("grog", &i.arrays, "trajectory")?;
    let (cal, block, cal_items) = i
        .complex_lead("calibration")
        .ok_or_else(|| Error::Value("grog: requires the array calibration".into()))?;
    let sizes = Sizes {
        coils,
        m: dims[dims.len() - 1],
        plane: (c.grid.h, c.grid.w),
        patterns,
        fits: cal_items,
    };
    let block = (block[1], block[2]);
    let lam = p.number("lam")?;
    let plan = match s.grog_host(cal, traj)? {
        None => None,
        Some((cal, traj)) => {
            let mut plan = Plan::default();
            for t in traj.chunks(2 * sizes.m) {
                bins(t, sizes.plane, &mut plan)?;
            }
            let size = sizes.operators();
            plan.operators.resize(cal_items * size, C32::default());
            let block_len = coils * block.0 * block.1;
            let threads = s.grog_threads();
            try_for_each_run(&mut plan.operators, size, threads, |first, run| {
                for (k, out) in run.chunks_mut(size).enumerate() {
                    let item = first + k;
                    let from = &cal[item * block_len..][..block_len];
                    operators(from, block, lam, out)
                        .map_err(|e| Error::Value(format!("grog: item {item}: {e}")))?;
                }
                Ok::<_, Error>(())
            })?;
            Some(plan)
        }
    };
    s.grog(&sizes, plan.as_ref(), i.y.kspace()?, kspace, counts)?;
    rec.done(s)
}
