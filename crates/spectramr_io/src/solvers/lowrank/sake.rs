//! `sake`: Cadzow iteration on the block-Hankel matrix of multi-coil k-space: truncate the matrix
//! to its leading singular vectors, average back, put the measured samples back.

use super::Ops;
use super::dense::{Hankel, Keep, h, n};
use super::ritz::Ritz;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::kspace::KSPACE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Given, Op, Space, num, per};

const CADZOW: Algorithm = Algorithm {
    name: "cadzow",
    takes: Takes::Nothing,
};

const PARAMS: &[ParamSpec] = &[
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
    ParamSpec {
        name: "eigen",
        ty: Ty::Text,
        default: Default::Text("auto"),
        must: Must::OneOf(&["auto", "full"]),
        doc: "auto: after the first iteration the rank's vectors are refined by subspace \
              iteration, with a full decomposition for the items that fail its check; an item that \
              fails three times in a row takes full ones to the end. full: a full \
              decomposition every iteration.",
    },
];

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
    blank_items: false,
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
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    let g = hankel((s.coils.coils, grid.h, grid.w), p)?;
    keep(p, &g).map(|_| ())
}

fn hankel((coils, h, w): (usize, usize, usize), p: &Params) -> Result<Hankel> {
    let kernel = p.count("kernel")?;
    if kernel > h.min(w) {
        return Err(Error::Value(format!(
            "sake: a {kernel} x {kernel} window does not fit a {h} x {w} plane"
        )));
    }
    Ok(Hankel {
        coils,
        h,
        w,
        kernel,
    })
}

fn keep(p: &Params, g: &Hankel) -> Result<Keep> {
    match (p.integer("rank")?, p.maybe("threshold")?) {
        (Some(r), None) => {
            let most = g.rows().min(g.cols());
            if r as usize >= most {
                return Err(Error::Value(format!(
                    "sake: rank {r} keeps every singular vector of a {} x {} matrix",
                    g.rows(),
                    g.cols()
                )));
            }
            Ok(Keep::Rank(r as usize))
        }
        (None, Some(t)) if t < 1.0 => Ok(Keep::Threshold(t)),
        (None, Some(t)) => Err(Error::Value(format!(
            "sake: threshold is a fraction of the largest singular value, got {t}"
        ))),
        _ => Err(Error::Value(
            "sake: give exactly one of rank and threshold".into(),
        )),
    }
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let Given::Kspace(y) = i.y else {
        return Err(Error::Value("sake: needs kspace".into()));
    };
    let (c, plane) = (i.coils, (i.coils.grid.h, i.coils.grid.w));
    let g = hankel((c.coils, plane.0, plane.1), p)?;
    let keep = keep(p, &g)?;
    let rank = match keep {
        Keep::Rank(r) => Some(r),
        Keep::Threshold(_) => None,
    };
    let (items, x) = (s.items(), &mut out[0]);
    let mask = (&i.mask.0, i.mask.1);
    let mut eig = Ritz::new(s, g.cols(), rank, p.text("eigen")? == "full")?;
    let k = eig.columns();
    // Only the rank's vectors are multiplied: the guard vectors have gain 0.
    let mut top = match keep {
        Keep::Rank(r) if r < k => {
            let pairs = (s.reals(items, r)?, s.mat(items, g.cols(), r)?);
            Some((pairs.0, pairs.1, s.scalars(1.0)?))
        }
        _ => None,
    };
    let used = rank.map_or(k, |r| r.min(k));
    let work = s.work(items, g.cols())?;
    let mut lifted = s.mat(1, g.rows(), g.cols())?;
    let mut product = s.mat(1, g.rows(), used)?;
    let mut gram = s.mat(items, g.cols(), g.cols())?;
    let mut basis = s.mat(items, g.cols(), used)?;
    let mut gains = s.reals(items, used)?;
    let (mut z, mut d) = (s.vector(g.samples())?, s.vector(g.samples())?);
    let (size, data, full) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    let judged = s.scalars(0.0)?;
    s.copy(y, x)?;
    s.weigh(&c, mask, x)?;
    norm(s, x, &data)?;
    let max_iter = p.count("max_iter")?;
    for it in 0..max_iter {
        for item in 0..items {
            s.lift(&g, x, item, &mut lifted)?;
            s.gemm(
                &work,
                1.0,
                h(&lifted, 0),
                n(&lifted, 0),
                0.0,
                (&mut gram, item),
            )?;
        }
        eig.run(s, &work, &gram, it == 0)?;
        s.map(Op::Add, per(&full), per(&eig.flags), &full)?;
        let (theta, u) = match &mut top {
            Some((theta, u, all)) => {
                s.take_top(&eig.theta, &eig.u, all, theta, u)?;
                (&*theta, &*u)
            }
            None => (&eig.theta, &eig.u),
        };
        s.gains(theta, keep, &mut gains)?;
        s.scale_cols(1.0, u, Some(&gains), 0.0, &mut basis)?;
        for item in 0..items {
            // With one item `lifted` still holds its matrix.
            if items > 1 {
                s.lift(&g, x, item, &mut lifted)?;
            }
            s.gemm(
                &work,
                1.0,
                n(&lifted, 0),
                n(&basis, item),
                0.0,
                (&mut product, 0),
            )?;
            s.gemm(
                &work,
                1.0,
                n(&product, 0),
                h(u, item),
                0.0,
                (&mut lifted, 0),
            )?;
            s.unlift(&g, &lifted, item, &mut z)?;
        }
        // d = M (y - z), then x_new = z + d, the measured samples put back.
        s.copy(y, &mut d)?;
        s.axpby(num(-1.0), &z, num(1.0), &mut d)?;
        s.weigh(&c, mask, &mut d)?;
        if it + 1 == max_iter {
            let r = rec.at(Stat::DataResidual);
            norm(s, &d, r)?;
            s.map(Op::Div, per(r), per(&data), r)?;
            s.tail(&gram, theta, &gains, rec.at(Stat::TailEnergy))?;
        }
        s.axpby(num(1.0), &z, num(1.0), &mut d)?;
        if it + 1 == max_iter {
            s.axpby(num(-1.0), &d, num(1.0), x)?;
            let r = rec.at(Stat::Residual);
            norm(s, x, r)?;
            norm(s, &d, &size)?;
            // A quotient of non-finite norms reads 0, so the norms are judged first.
            s.map(Op::Add, per(r), per(&size), &judged)?;
            s.map(Op::Within, per(&judged), num(-1.0), rec.at(Stat::Status))?;
            s.map(Op::Div, per(r), per(&size), r)?;
            // 0 for finite norms, NaN otherwise.
            s.map(Op::Sub, per(&judged), per(&judged), &judged)?;
            for stat in [Stat::Residual, Stat::DataResidual] {
                s.map(Op::Add, per(rec.at(stat)), per(&judged), rec.at(stat))?;
            }
        }
        s.copy(&d, x)?;
    }
    rec.put(s, Stat::Iterations, num(max_iter as f64))?;
    rec.put(s, Stat::FullSteps, per(&full))?;
    rec.put(s, Stat::SubspaceSteps, per(&eig.tried))
}

fn norm<S: Space>(s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
    s.dot(x, x, out)?;
    s.map(Op::Sqrt, per(out), num(0.0), out)
}
