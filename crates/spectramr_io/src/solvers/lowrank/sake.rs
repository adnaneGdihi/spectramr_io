//! `sake`: Cadzow iteration on the block-Hankel matrix of multi-coil k-space: truncate the matrix
//! to its leading singular vectors, average back, put the measured samples back.

use super::Ops;
use super::dense::{Hankel, Keep};
use super::project::Project;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Given, Op, Space, Status, num, per};

const CADZOW: Algorithm = Algorithm {
    name: "cadzow",
    takes: Takes::Nothing,
};

const KSPACE: OutputSpec = OutputSpec {
    name: "kspace",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coils, Dim::Plane],
};

pub const CHOICE: &[ParamSpec] = &[
    ParamSpec {
        name: "rank",
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(1.0),
        doc: "Singular vectors kept. Give rank or threshold, not both; there is no default.",
    },
    ParamSpec {
        name: "threshold",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "Keep the singular values above this fraction of the largest (below 1). Every \
              iteration then takes a full eigendecomposition.",
    },
];
pub const KERNEL: &[ParamSpec] = &[
    ParamSpec {
        name: "kernel",
        ty: Ty::Int,
        default: Default::Int(6),
        must: Must::AtLeast(2.0),
        doc: "Side of the square window.",
    },
    ParamSpec {
        name: "max_iter",
        ty: Ty::Int,
        default: Default::Int(50),
        must: Must::AtLeast(1.0),
        doc: "Iterations; all are run.",
    },
];
pub const EIGEN: &[ParamSpec] = &[ParamSpec {
    name: "eigen",
    ty: Ty::Text,
    default: Default::Text("auto"),
    must: Must::OneOf(&["auto", "full"]),
    doc: "auto: after the first iteration the rank's vectors are refined by subspace \
          iteration, with a full decomposition for the items that fail its check; an item that \
          fails three times in a row takes full ones to the end. full: a full decomposition \
          every iteration.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "sake",
    doc: "Calibrationless completion of multi-coil k-space: the block-Hankel matrix of all coils \
          has low rank. Non-convex, so it never reports converged.",
    citation: "Shin et al., Magn Reson Med 72:959 (2014)",
    family: Family::StructuredLowRank,
    algorithm: CADZOW,
    operator: "sampling",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Lifted,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "below the coil count without calibration lines",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: &[],
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[CHOICE, KERNEL, EIGEN],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    let g = hankel("sake", (s.coils.coils, grid.h, grid.w), p)?;
    keep("sake", p, &g).map(|_| ())
}

pub fn hankel(method: &str, (coils, h, w): (usize, usize, usize), p: &Params) -> Result<Hankel> {
    let kernel = p.count("kernel")?;
    if kernel > h.min(w) {
        return Err(Error::Value(format!(
            "{method}: a {kernel} x {kernel} window does not fit a {h} x {w} plane"
        )));
    }
    Ok(Hankel {
        coils,
        h,
        w,
        kernel: (kernel, kernel),
    })
}

pub fn keep(method: &str, p: &Params, g: &Hankel) -> Result<Keep> {
    match (p.integer("rank")?, p.maybe("threshold")?) {
        (Some(r), None) => {
            let most = g.rows().min(g.cols());
            if r as usize >= most {
                return Err(Error::Value(format!(
                    "{method}: rank {r} keeps every singular vector of a {} x {} matrix",
                    g.rows(),
                    g.cols()
                )));
            }
            Ok(Keep::Rank(r as usize))
        }
        (None, Some(t)) if t < 1.0 => Ok(Keep::Threshold(t)),
        (None, Some(t)) => Err(Error::Value(format!(
            "{method}: threshold is a fraction of the largest singular value, got {t}"
        ))),
        _ => Err(Error::Value(format!(
            "{method}: give exactly one of rank and threshold"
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
    let (c, grid) = (i.coils, i.coils.grid);
    let g = hankel("sake", (c.coils, grid.h, grid.w), p)?;
    let lift = Project::new(
        s,
        g,
        keep("sake", p, &g)?,
        p.text("eigen")? == "full",
        false,
    )?;
    iterate(s, &i, p, lift, &mut out[0], rec, true)
}

/// Cadzow iterations from the data. With `consistent` the measured samples are put back after
/// every projection; else all samples are data and the projection is the iterate.
pub fn iterate<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    mut lift: Project<S>,
    x: &mut S::Vector,
    rec: &Record<S>,
    consistent: bool,
) -> Result<()> {
    let Given::Kspace(y) = i.y else {
        return Err(Error::Value("structured low rank: needs kspace".into()));
    };
    let (c, mask) = (i.coils, (&i.mask.0, i.mask.1));
    let mut d = s.vector(c.data())?;
    let (size, data, full) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    s.copy(y, x)?;
    if consistent {
        s.weigh(&c, mask, x)?;
    }
    norm(s, x, &data)?;
    let max_iter = p.count("max_iter")?;
    for it in 0..max_iter {
        lift.apply(s, x, it == 0)?;
        s.map(Op::Add, per(&full), per(&lift.eig.flags), &full)?;
        // d = M (y - z), then x_new = z + d, the measured samples put back.
        s.copy(y, &mut d)?;
        s.axpby(num(-1.0), &lift.z, num(1.0), &mut d)?;
        if consistent {
            s.weigh(&c, mask, &mut d)?;
        }
        if it + 1 == max_iter {
            let r = rec.at(Stat::DataResidual);
            norm(s, &d, r)?;
            s.map(Op::Div, per(r), per(&data), r)?;
            let tail = rec.at(Stat::TailEnergy);
            s.tail(&lift.gram, &lift.eig.theta, &lift.gains, tail)?;
        }
        if consistent {
            s.axpby(num(1.0), &lift.z, num(1.0), &mut d)?;
        } else {
            s.copy(&lift.z, &mut d)?;
        }
        if it + 1 == max_iter {
            s.axpby(num(-1.0), &d, num(1.0), x)?;
            let r = rec.at(Stat::Residual);
            norm(s, x, r)?;
            norm(s, &d, &size)?;
            s.map(Op::Div, per(r), per(&size), r)?;
        }
        s.copy(&d, x)?;
    }
    finish(s, rec, max_iter, &full, &lift)
}

/// The record of a non-convex iteration: all iterations ran, and it never claims `converged`.
pub fn finish<S: Ops>(
    s: &S,
    rec: &Record<S>,
    iterations: usize,
    full: &S::Scalars,
    lift: &Project<S>,
) -> Result<()> {
    rec.put(s, Stat::Iterations, num(iterations as f64))?;
    rec.put(s, Stat::FullSteps, per(full))?;
    rec.put(s, Stat::SubspaceSteps, per(&lift.eig.tried))?;
    let status = rec.at(Stat::Status);
    s.map(
        Op::Within,
        per(rec.at(Stat::Residual)),
        num(f64::INFINITY),
        status,
    )?;
    // Within calls a finite residual converged, which these methods may never claim.
    s.map(Op::Sub, per(status), num(Status::Converged.code()), status)?;
    s.map(Op::IsZero, per(status), num(0.0), status)?;
    s.map(Op::Sub, num(1.0), per(status), status)?;
    s.map(Op::Mul, per(status), num(Status::NonFinite.code()), status)
}

pub fn norm<S: Space>(s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
    s.dot(x, x, out)?;
    s.map(Op::Sqrt, per(out), num(0.0), out)
}
