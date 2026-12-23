//! `kt_blast`: SENSE with a Gaussian prior in x-f space whose variances are those of training
//! data (k-t BLAST with one coil, k-t SENSE with more).

use super::Ops;
use super::lattice::KT_LATTICE;
use super::weighted::{Weighted, about};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::lowrank::temporal::Frames;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat, rhs};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::reg::Pair;
use crate::solvers::space::{Coef, Norm, Op, num, per};

const PRIOR: Pair = Pair {
    g: "weighted_squared_l2",
    transform: "temporal_fft",
    exact_prox: true,
    quadratic: true,
};
const STOP: &[ParamSpec] = &stop(100, 1e-5, 1e-7);
const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc: "The variance of the noise in y. Relative: the absolute value is mu L peak^2, L the \
              bound of ||A||^2 and peak = max |F (training - x_ref)|. The best value depends on \
              the data, try 1e-6 to 1e-3.",
    },
    SCALE,
];
const TRAINING: ArraySpec = ArraySpec::complex(
    "training",
    3,
    "The series (frames, h, w) at low resolution, combined over the coils, in the units of the \
     image: |F (training - x_ref)| is the standard deviation expected of each x-f coefficient.",
)
.per_item();

pub static META: SolverMeta = SolverMeta {
    name: "kt_blast",
    doc: "k-t BLAST / k-t SENSE: argmin 1/2 ||A x - y||^2 + mu/2 ||F (x - x_ref) / s||^2, F the \
          orthonormal DFT along the frames and s = |F (training - x_ref)|. A coefficient the \
          training data lack stays that of x_ref.",
    citation: "Tsao et al., Magn Reson Med 50:1031 (2003)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[PRIOR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Lattice,
    accel_limit: "none hard; where the coils alone resolve the aliases the prior only adds bias",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage, Input::Adjoint],
    arrays: &[TRAINING],
    outputs: &[IMAGE],
    quality: &[KT_LATTICE],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: |s, _| {
        frames("kt_blast", s)?;
        let g = s.coils.grid;
        let want = [g.frames, g.h, g.w];
        match s.array("training") {
            Some(d) if d.ends_with(&want) => Ok(()),
            got => Err(Error::Value(format!(
                "kt_blast: training must be a series {want:?}, got {got:?}"
            ))),
        }
    },
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    let plane = (g.h, g.w);
    let n = i.coils.image();
    let (mut b, mut c) = (s.vector(n)?, s.vector(n)?);
    let Some((training, _)) = i.complex(TRAINING.name) else {
        return Err(Error::Value("kt_blast: requires training".into()));
    };
    s.share(training, x)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(-1.0), r, num(1.0), x)?;
    }
    let f = Frames::new(s, g.frames, plane)?;
    f.analyse(s, x, &mut c)?;
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    rhs(s, &mut a, i.y, &mut b)?;
    let peak = s.scalars(0.0)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    s.measure(Norm::Peak, plane, (0, 0), &c, &peak)?;
    refuse_training(s, rec.at(Stat::DataScale), &peak)?;

    // The weights are over their peak D, which divides mu by D^2.
    let (unit, lam) = (s.scalars(0.0)?, s.scalars(p.number("mu")?)?);
    s.map(Op::Mul, per(&peak), per(&peak), &unit)?;
    rec.norm2(s, &mut a, None)?;
    if p.text("lambda_scale")? == "absolute" {
        s.map(Op::Div, per(&lam), per(&unit), &lam)?;
    } else {
        s.map(Op::Mul, per(&lam), per(rec.at(Stat::Lipschitz)), &lam)?;
    }
    s.map(Op::Mul, per(&lam), per(&unit), rec.at(Stat::Lam))?;

    about(s, &mut a, i.x_ref, x, &mut b)?;
    let mut m = Weighted::new(s, a, Some(f), lam)?;
    let mut q = s.vector(n)?;
    s.power_weights(1.0, &peak, &c, &mut m.w, &mut q)?;
    s.zero(&mut q)?;
    m.analyse(s, &b, &mut c)?;
    m.weigh(s, &c, &mut b)?;
    let rule = p.rule(S::HOST)?;
    let mut apply = |s: &S, v: &S::Vector, o: &mut S::Vector| m.normal(s, v, o);
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&q, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut q)?;
    rec.gate(s, &cg.gate)?;
    m.weigh(s, &q, &mut c)?;
    m.synthesise(s, &c, x)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(1.0), r, num(1.0), x)?;
    }
    rec.objective(s, &mut m.a, (x, i.y), None)?;
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    s.dot(&q, &q, &extra)?;
    let half = Coef {
        k: 0.5,
        s: Some(&m.lam),
    };
    s.map(Op::Mul, per(&extra), half, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)
}

/// Training data that are not finite, or 0 about `x_ref` where the item has a signal. Two reads,
/// in setup.
fn refuse_training<S: Ops>(s: &S, data: &S::Scalars, training: &S::Scalars) -> Result<()> {
    let (Some(d), Some(t)) = (s.read(data)?, s.read(training)?) else {
        return Ok(());
    };
    let bad = |(d, t): (&f64, &f64)| !t.is_finite() || (*t == 0.0 && *d > 0.0);
    match d.iter().zip(&t).position(bad) {
        Some(e) => Err(Error::Value(format!(
            "kt_blast: the training data of item {e} are not finite, or equal x_ref everywhere"
        ))),
        None => Ok(()),
    }
}
