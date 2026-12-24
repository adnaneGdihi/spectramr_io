//! SENSE with a Gaussian prior on the coefficients of a transform along the frames, whose variances
//! are those of training data: the run of [`super::kt_blast`] and [`super::kt_pca`].

use super::Ops;
use super::along::Along;
use super::weighted::{Weighted, about};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::cg::Cg;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat, rhs};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::space::{Norm, Op, num, per};

pub const STOP: &[ParamSpec] = &stop(100, 1e-5, 1e-7);
pub const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc: "The variance of the noise in y. Relative: the absolute value is mu L peak^2, L the \
              bound of ||A||^2 and peak = max |F (training - x_ref)|, F the \
              method's transform along the frames. The best value depends on \
              the data, try 1e-6 to 1e-3.",
    },
    SCALE,
];
pub const TRAINING: ArraySpec = ArraySpec::complex(
    "training",
    3,
    "The series (frames, h, w) at low resolution, combined over the coils, in the units of the \
     image: |F (training - x_ref)| is the standard deviation expected of each \
     coefficient, F the method's transform along the frames.",
)
.per_item()
.shaped(&[Extent::Coupled, Extent::Plane]);

/// Solves for the coefficients of the transform that `along` makes of the series
/// `training - x_ref`.
pub fn solve<S: Ops>(
    name: &str,
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
    along: impl FnOnce(&S, &S::Vector) -> Result<Along<S>>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    let plane = (g.h, g.w);
    let n = i.coils.image();
    let mut b = s.vector(n)?;
    let Some((training, _)) = i.complex(TRAINING.name) else {
        return Err(Error::Value(format!("{name}: requires training")));
    };
    s.share(training, x)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(-1.0), r, num(1.0), x)?;
    }
    let f = along(s, x)?;
    let k = f.len();
    let mut c = s.vector(k)?;
    f.analyse(s, x, &mut c)?;
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    rhs(s, &mut a, i.y, &mut b)?;
    let peak = s.scalars(0.0)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    s.measure(Norm::Peak, plane, (0, 0), &c, &peak)?;
    refuse_training(name, s, rec.at(Stat::DataScale), &peak)?;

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
    let (mut q, mut r) = (s.vector(k)?, s.vector(k)?);
    s.power_weights(1.0, &peak, &c, &mut m.w, &mut q)?;
    s.zero(&mut q)?;
    m.analyse(s, &b, &mut c)?;
    m.weigh(s, &c, &mut r)?;
    let rule = p.rule(S::HOST)?;
    let mut apply = |s: &S, v: &S::Vector, o: &mut S::Vector| m.normal(s, v, o);
    let mut cg = Cg::start(s, k, rule, &mut apply, &r, (&q, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut q)?;
    rec.gate(s, &cg.gate)?;
    m.weigh(s, &q, &mut c)?;
    m.synthesise(s, &c, x)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(1.0), r, num(1.0), x)?;
    }
    rec.objective(s, &mut m.a, (x, i.y), None)?;
    rec.quadratic(s, (0.5, &m.lam), (&q, &q))
}

/// Training data that are not finite, or 0 about `x_ref` where the item has a signal. Two reads,
/// in setup.
fn refuse_training<S: Ops>(
    name: &str,
    s: &S,
    data: &S::Scalars,
    training: &S::Scalars,
) -> Result<()> {
    let (Some(d), Some(t)) = (s.read(data)?, s.read(training)?) else {
        return Ok(());
    };
    let bad = |(d, t): (&f64, &f64)| !t.is_finite() || (*t == 0.0 && *d > 0.0);
    match d.iter().zip(&t).position(bad) {
        Some(e) => Err(Error::Value(format!(
            "{name}: the training data of item {e} are not finite, or equal x_ref everywhere"
        ))),
        None => Ok(()),
    }
}
