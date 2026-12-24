//! `mussels`: multi-shot reconstruction where the block-Hankel matrix of the shot images' k-space,
//! the shots as channels, has low rank: a gradient step on SENSE, then the rank projection.

use super::Ops;
use super::dense::{Hankel, Keep};
use super::project::Project;
use super::ritz::Start;
use super::sake::{self, CHOICE, EIGEN, KERNEL};
use super::shared::{FRAME, frames, norm};
use crate::core::error::{Error, Result};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::LIPSCHITZ;
use crate::solvers::methods::{Inputs, Record, Stat, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{ParamSpec, Params};
use crate::solvers::space::{Given, Op, num, per};

const PROXIMAL: Algorithm = Algorithm {
    name: "proximal_gradient",
    takes: Takes::Nothing,
};

const STEP: &[ParamSpec] = &[LIPSCHITZ];

pub static META: SolverMeta = SolverMeta {
    name: "mussels",
    doc: "Multi-shot diffusion reconstruction without phase estimates: the k-space neighbourhoods \
          of the shot images, taken together, have low rank. The shots are the frames of kspace. \
          Non-convex with a rank, so it never reports converged.",
    citation: "Mani et al., Magn Reson Med 78:494 (2017)",
    algorithm: PROXIMAL,
    operator: "sense_cartesian",
    input_domain: Domain::Kspace,
    output_domain: Domain::Image,
    accel_limit: "below the coil count times the shots",
    workflows: &[Workflow::DiffusionWeighted],
    coupled: FRAME,
    required: &[Input::Mask, Input::Maps],
    outputs: &[IMAGE],
    params: &[CHOICE, KERNEL, EIGEN, STEP],
    refuse,
    sampling: Sampling::Uniform,
    ..sake::META
};

fn setup(s: (usize, usize, usize), p: &Params) -> Result<(Hankel, Keep)> {
    let g = sake::hankel("mussels", s, p)?;
    Ok((g, sake::keep("mussels", p, &g)?))
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    frames("mussels", s)?;
    let grid = s.coils.grid;
    setup((grid.frames, grid.h, grid.w), p).map(|_| ())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let grid = i.coils.grid;
    let plane = (grid.h, grid.w);
    let (g, keep) = setup((grid.frames, grid.h, grid.w), p)?;
    let start = (p.text("eigen")? == "full", Start::Full);
    let mut lift = Project::new(s, g, keep, start, false)?;
    let Given::Kspace(_) = i.y else {
        return Err(Error::Value("mussels: needs kspace".into()));
    };
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let n = a.image_len();
    let (mut b, mut v) = (s.vector(n)?, s.vector(n)?);
    let mut old = s.vector(n)?;
    rhs(s, &mut a, i.y, &mut b)?;
    rec.norm2(s, &mut a, p.maybe("lipschitz")?)?;
    let step = rec.at(Stat::Step);
    s.map(Op::Div, num(1.0), per(rec.at(Stat::Lipschitz)), step)?;
    s.copy(&b, x)?;
    s.scale(per(step), x)?;
    let (full, size) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let max_iter = p.count("max_iter")?;
    for it in 0..max_iter {
        if it + 1 == max_iter {
            s.copy(x, &mut old)?;
        }
        a.normal(s, x, &mut v)?;
        s.relax(step, x, &b, &mut v)?;
        s.fft2c(plane, false, &mut v, x)?;
        lift.apply(s, &v)?;
        s.map(Op::Add, per(&full), per(&lift.eig.flags), &full)?;
        s.copy(&lift.z, x)?;
        s.fft2c(plane, true, x, &mut v)?;
    }
    s.axpby(num(-1.0), x, num(1.0), &mut old)?;
    let r = rec.at(Stat::Residual);
    norm(s, &old, r)?;
    norm(s, x, &size)?;
    lift.tail(s, rec.at(Stat::TailEnergy))?;
    let mark = sake::finish(s, rec, max_iter, &full, &lift, &size)?;
    rec.objective(s, &mut a, (x, i.y), None)?;
    let r = rec.at(Stat::DataResidual);
    s.map(Op::Add, per(r), per(&mark), r)
}
