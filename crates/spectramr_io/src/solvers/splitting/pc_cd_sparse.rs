//! `pc_cd_sparse`: phase-contrast compressed sensing with a sparse complex difference of the
//! encodings (Kwak 2013), by primal-dual hybrid gradient.

use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat, absolute};
use super::super::params::{Default, Must, ParamSpec, Params, SCALE};
use super::super::reg::{Pair, Split, l1};
use super::super::space::{Norm, Op, per};
use super::pdhg::{Options, PDHG, Pdhg};
use super::primal_dual::{STEPS, STOP, constraint};
use super::shared::{Problem, buffers, problem, report};
use super::terms::Term;
use super::{Along, Stencil};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;

pub const PAIR: Pair = Pair {
    g: "l1",
    transform: "encoding_difference",
    exact_prox: false,
    quadratic: false,
};

/// `lam ||x||_1`, or `lam ||D x||_1` with `D` the forward differences along the frame (encoding)
/// axis, 0 past the last.
struct Sparse<S: Backend> {
    lam: S::Scalars,
    /// `(frames, n / frames)`: the frame axis seen as the rows of a plane.
    plane: (usize, usize),
    difference: bool,
}

impl<S: Backend> Sparse<S> {
    fn len(&self) -> usize {
        self.plane.0 * self.plane.1
    }

    fn map(&self, s: &S, adjoint: bool, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        if !self.difference {
            return s.copy(x, y);
        }
        let op = Stencil {
            along: Along::H,
            adjoint,
            neumann: true,
        };
        s.stencil(self.plane, self.len(), op, (1.0, false), (x, 0), (y, 0))
    }
}

impl<S: Backend> Split<S> for Sparse<S> {
    fn dual_len(&self) -> usize {
        self.len()
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        self.map(s, false, x, u)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.map(s, true, u, x)
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(per(&self.lam), self.plane, (0, 0), u)
    }

    fn norm2(&self) -> f64 {
        if self.difference { 4.0 } else { 1.0 }
    }
}

impl<S: Backend> Term<S> for Sparse<S> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        s.measure(Norm::One, self.plane, (0, 0), u, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "pc_cd_sparse",
    doc: "Phase-contrast CS-SENSE of all encodings (..., Ns, C, H, W) together: argmin 1/2 ||A x \
          - y||^2 + lam ||x||_1 + lam_difference ||D x||_1, D the forward differences of the \
          complex images along the encoding axis, by primal-dual hybrid gradient. Images come back \
          per encoding.",
    citation: "Kwak et al., Magn Reson Med 70:1125 (2013)",
    family: Family::PrimalDual,
    algorithm: PDHG,
    operator: "sense_cartesian",
    regularisers: &[l1::PAIR, PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: &[Workflow::Flow],
    task: Task::Reconstruction,
    signal_model: Some("phase_contrast"),
    voxelwise: false,
    coupled: &["encoding"],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[
        &[
            ParamSpec {
                name: "lam",
                ty: Ty::Number,
                default: Default::Required,
                must: Must::AtLeast(0.0),
                doc: "The weight of the images' L1 norm, relative to max |A^H y|.",
            },
            ParamSpec {
                name: "lam_difference",
                ty: Ty::Number,
                default: Default::Required,
                must: Must::AtLeast(0.0),
                doc: "The weight of the encoding difference's L1 norm, relative to max |A^H y|.",
            },
            SCALE,
        ],
        STEPS,
        STOP,
    ],
    refuse: |s, _| {
        if s.coils.grid.frames < 2 {
            return Err(Error::Value(
                "pc_cd_sparse: needs at least 2 encodings (..., Ns, C, H, W)".into(),
            ));
        }
        Ok(())
    },
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let g = i.coils.grid;
    let y = i.y;
    let Problem { mut a, b, lam, my } = problem(s, i, p, x, rec, true)?;
    let other = s.scalars(0.0)?;
    let weight = p.number("lam_difference")?;
    absolute(s, weight, p, rec.at(Stat::DataScale), &other)?;
    let plane = (g.frames, g.n() / g.frames);
    let mut sparse = Sparse::<S> {
        lam,
        plane,
        difference: false,
    };
    let mut difference = Sparse::<S> {
        lam: other,
        plane,
        difference: true,
    };
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut sparse, &mut difference];
    let o = Options {
        rule: p.rule(S::HOST)?,
        sigma: p.number("sigma")?,
        gradient: false,
        constraint: constraint(p)?,
    };
    let my = my.ok_or_else(|| Error::Runtime("pc_cd_sparse: no weighted data".into()))?;
    let lip = rec.at(Stat::Lipschitz);
    let mut f = Pdhg::start(s, o, &mut a, terms, lip, &b, my, x)?;
    let mut kx = buffers(s, terms)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, terms)?;
    s.copy(&f.x, x)?;
    rec.put(s, Stat::Step, per(f.step()))?;
    rec.gate(s, &f.gate)?;
    report(s, rec, &mut a, (x, y), terms, (&mut kx, &value))
}
