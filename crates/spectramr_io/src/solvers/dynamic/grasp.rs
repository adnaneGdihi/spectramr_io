//! `grasp`: temporal total variation on a series of non-Cartesian frames, each with a trajectory of
//! its own (GRASP, golden-angle radial sparse parallel MRI).

use super::temporal_tv::{self, TemporalTv};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat, absolute, rhs};
use crate::solvers::noncart::sense_nufft::SenseNufft;
use crate::solvers::noncart::{NUFFT, off_grid};
use crate::solvers::ops::unit::Unit;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::space::{Norm, Op, per};
use crate::solvers::splitting::pdhg::{CONDAT_VU, Constraint, Options, Pdhg};
use crate::solvers::splitting::shared::{WEIGHT, buffers, report};

const FRAMES: ArraySpec = ArraySpec::real(
    "trajectory",
    3,
    "(E, 2, M) per item or once for all: the samples of each of the E frames, row 0 along the \
     image's first axis, in [-pi, pi].",
)
.in_unit("rad/voxel")
.per_item();

const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "boundary",
        ty: Ty::Text,
        default: Default::Text("neumann"),
        must: Must::OneOf(&["neumann", "periodic"]),
        doc: "neumann: the differences end at the last frame; periodic: it is followed by the \
              first, for a cycle such as binned heart phases.",
    },
    ParamSpec {
        name: "sigma",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::Above(0.0),
        doc: "The dual step, for the operator scaled to norm 1; the primal one follows from it.",
    },
];
const STOP: &[ParamSpec] = &stop(300, 1e-3, 1e-6);

pub static META: SolverMeta = SolverMeta {
    name: "grasp",
    doc: "Golden-angle radial sparse parallel MRI, or any trajectory per frame: argmin \
          1/2 ||W^(1/2) (N S x - y)||^2 + lam sum |x_(t+1) - x_t|, N the unnormalised NUFFT of each \
          frame, by the primal-dual method of Condat and Vu on the Toeplitz normal operator.",
    citation: "Feng et al., Magn Reson Med 72:707 (2014); Condat, J Optim Theory Appl 158:460 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    regularisers: &[temporal_tv::PAIR],
    tier: 2,
    sampling: Sampling::Incoherent,
    workflows: MULTI_FRAME,
    coupled: FRAME,
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[FRAMES],
    params: &[WEIGHT, OPTIONS, STOP],
    refuse,
    ..NUFFT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let frames = s.coils.grid.frames;
    if frames < 2 {
        return Err(Error::Value(format!(
            "grasp: couples the frames of a series (the last leading dim of kspace), got {frames}"
        )));
    }
    match s.array("trajectory") {
        Some([_, e, 2, _]) if *e == frames => Ok(()),
        got => Err(Error::Value(format!(
            "grasp: trajectory must be ({frames}, 2, M) per item, one for each frame, got {got:?}"
        ))),
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    let series = (g.frames, g.h * g.w);
    let periodic = match p.text("boundary")? {
        "neumann" => false,
        "periodic" => true,
        other => return Err(Error::Value(format!("unknown boundary {other:?}"))),
    };
    let off = off_grid(META.name, &i.arrays)?;
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let mut b = s.vector(g.n())?;
    rhs(s, &mut a, i.y, &mut b)?;
    s.measure(Norm::Peak, series, (0, 0), &b, rec.at(Stat::DataScale))?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    rec.norm2(s, &mut a, None)?;
    match i.x_init {
        Some(v) => s.copy(v, x)?,
        None => s.zero(x)?,
    }

    // The same problem divided by the bound of ||A||^2: its minimiser is the same.
    let mut a = Unit::new(s, a, rec.at(Stat::Lipschitz))?;
    let (one, scaled) = (s.scalars(1.0)?, s.scalars(0.0)?);
    s.scale(per(&a.inverse), &mut b)?;
    s.map(Op::Mul, per(&lam), per(&a.inverse), &scaled)?;
    let mut term = TemporalTv::new(scaled, series, periodic);
    let o = Options {
        rule: p.rule(S::HOST)?,
        sigma: p.number("sigma")?,
        gradient: true,
        constraint: Constraint::None,
    };
    let none = s.vector(0)?;
    let mut f = Pdhg::start(s, o, &mut a, &mut [&mut term], &one, &b, none, x)?;
    let mut kx = buffers(s, &[&mut term])?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, &mut [&mut term])?;
    s.copy(&f.x, x)?;
    s.map(Op::Mul, per(f.step()), per(&a.inverse), rec.at(Stat::Step))?;
    rec.gate(s, &f.gate)?;
    let mut term = TemporalTv::new(lam, series, periodic);
    report(
        s,
        rec,
        &mut a.a,
        (x, i.y),
        &mut [&mut term],
        (&mut kx, &value),
    )
}
