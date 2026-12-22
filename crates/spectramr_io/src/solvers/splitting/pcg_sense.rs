//! `pcg_sense`: `cg_sense`'s normal equations preconditioned by the coil intensity
//! `D = (sum_c |S_c|^2 + mu)^-1` (Pruessmann et al. 2001): CG on `D^1/2 N D^1/2 z = D^1/2 b` with
//! `x = D^1/2 z`. The stopping residual is the preconditioned one.

use super::super::algo::cg::{CG, Cg};
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat, absolute, rhs};
use super::super::ops::{Operator, sense::Sense};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use super::super::reg::{Prox, l2, l2::L2};
use super::super::space::{Coils, Lead, Op, Space, num, per};
use super::Set;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;

const STOP: &[ParamSpec] = &stop(100, 1e-6, 1e-7);
const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::Above(0.0),
        doc: "The weight of mu/2 ||x||^2, relative to the bound L of ||A||^2. Above 0: it keeps \
              the preconditioner finite where the maps vanish. The stopping test and residual are those of the preconditioned system, ||D^1/2 r|| / ||D^1/2 A^H y||.",
    },
    SCALE,
];

pub static META: SolverMeta = SolverMeta {
    name: "pcg_sense",
    doc: "cg_sense with the coil-intensity preconditioner: the same minimiser, fewer iterations \
          where the maps' root-sum-of-squares varies.",
    citation: "Pruessmann et al., Magn Reson Med 46:638 (2001)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: nothing,
};

/// `out = d v` per element, `d` a vector of one image per item.
fn times<S: Space>(
    s: &S,
    c: &Coils,
    d: &S::Vector,
    v: &S::Vector,
    out: &mut S::Vector,
) -> Result<()> {
    let own = Coils {
        sets: 1,
        coils: 1,
        maps: Lead {
            items: c.grid.items,
            frames: c.grid.frames,
        },
        ..*c
    };
    s.expand(&own, d, v, out)
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (c, y) = (i.coils, i.y);
    let mut d = s.vector(c.image())?;
    let (mut ones, mut coils) = (s.vector(c.image())?, s.vector(c.data())?);
    // The image of ones: |0| times the phasor of 0.
    s.project(Set::Phasor, None, &mut ones)?;
    match &i.maps {
        Some(m) => {
            s.expand(&c, m, &ones, &mut coils)?;
            s.combine(&c, m, &coils, &mut d)?;
        }
        None => s.copy(&ones, &mut d)?,
    }
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let n = a.image_len();
    let mut b = s.vector(n)?;
    rhs(s, &mut a, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let mu = s.scalars(0.0)?;
    absolute(s, p.number("mu")?, p, rec.at(Stat::Lipschitz), &mu)?;
    rec.put(s, Stat::Lam, per(&mu))?;
    s.axpby(per(&mu), &ones, num(1.0), &mut d)?;
    s.project(Set::InverseRoot, None, &mut d)?;
    let (mut rhs, mut z) = (s.vector(n)?, s.vector(n)?);
    let (mut inner, mut applied) = (s.vector(n)?, s.vector(n)?);
    times(s, &c, &d, &b, &mut rhs)?;
    let mut l2 = L2::new(s, mu)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        times(s, &c, &d, v, &mut inner)?;
        a.normal(s, &inner, &mut applied)?;
        l2.add_gradient(s, &inner, &mut applied)?;
        times(s, &c, &d, &applied, out)
    };
    let rule = p.rule(S::HOST)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &rhs, (&z, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut z)?;
    cg.finish(s, &mut apply, &z)?;
    times(s, &c, &d, &z, x)?;
    rec.gate(s, &cg.gate)?;
    rec.objective(s, &mut a, (x, y), None)?;
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    l2.value(s, x, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)
}
