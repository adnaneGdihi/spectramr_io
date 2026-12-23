//! `storm`: frames on a smooth manifold, SENSE with a graph Laplacian across the frames (SToRM).
//! The graph comes from the caller: `spectramr_io.solvers.graph_laplacian` makes it from navigators.

use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::check::Shape;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::meta::*;
use crate::solvers::methods::{Array, Inputs, Named, Record, Stat, absolute, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::reg::Pair;
use crate::solvers::space::{Coef, Given, Grid, Op, num, per};

pub const STOP: &[ParamSpec] = &stop(100, 1e-6, 1e-7);
pub const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of lam/2 sum_ij L_ij <x_i, x_j>, relative to the bound of ||A||^2. The \
              best value depends on the data and on the size of the edges; try 0.01 to 1.",
    },
    SCALE,
];
pub const LAPLACIAN: ArraySpec = ArraySpec::complex(
    "laplacian",
    2,
    "The graph Laplacian (E, E) of the frames, Hermitian and positive semi-definite: D - W, W_ij \
     the likeness of frames i and j and D its row sums.",
);
pub const GRAPH: Pair = Pair {
    g: "squared_l2",
    transform: "graph_of_frames",
    exact_prox: false,
    quadratic: true,
};
pub const CITATION: &str = "Poddar and Jacob, IEEE Trans Med Imaging 35:1106 (2016)";

pub fn refuse(method: &str, s: &Shape) -> Result<()> {
    frames(method, s)?;
    let e = s.coils.grid.frames;
    match s.array("laplacian") {
        Some(&[a, b]) if (a, b) == (e, e) => Ok(()),
        got => Err(Error::Value(format!(
            "{method}: laplacian must be ({e}, {e}), one row for each frame, got {got:?}"
        ))),
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "storm",
    doc: "Dynamic SENSE that ties each frame to the frames like it (SToRM): argmin \
          1/2 ||A x - y||^2 + lam/2 sum_ij L_ij <x_i, x_j>, L the graph Laplacian of the frames.",
    citation: CITATION,
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[GRAPH],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[LAPLACIAN],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: |s, _| refuse("storm", s),
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let graph = graph(META.name, &i.arrays)?;
    let a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let to = (&mut out[0], rec);
    solve(s, a, (i.y, i.x_init), graph, i.coils.grid, p, to)
}

pub fn graph<'i, S: Backend>(method: &str, arrays: &'i [Named<S>]) -> Result<&'i S::Vector> {
    (arrays.iter())
        .find_map(|a| match &a.data {
            Array::Complex(v) if a.name == LAPLACIAN.name => Some(v),
            _ => None,
        })
        .ok_or_else(|| Error::Value(format!("{method}: requires the array laplacian")))
}

/// CG on `(A^H A + lam L) x = A^H y`, `L` along the frames.
pub fn solve<S: Backend, A: Operator<S>>(
    s: &S,
    mut a: A,
    (y, x_init): (Given<&S::Vector>, Option<&S::Vector>),
    graph: &S::Vector,
    g: Grid,
    p: &Params,
    (x, rec): (&mut S::Vector, &Record<S>),
) -> Result<()> {
    let (n, e, plane) = (g.n(), g.frames, (g.h, g.w));
    let (mut b, mut u) = (s.vector(n)?, s.vector(n)?);
    // An asymmetric L would leave CG without a symmetric system: compare L z with L^H z.
    let (size, off) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let mut v = s.vector(n)?;
    s.noise(1, x)?;
    s.mix_basis(graph, (e, e), false, plane, x, &mut u)?;
    s.mix_basis(graph, (e, e), true, plane, x, &mut v)?;
    s.dot_diff((&u, &v), (&u, &v), &off)?;
    s.dot(&u, &u, &size)?;
    if let (Some(off), Some(size)) = (s.read(&off)?, s.read(&size)?)
        && (off[0].is_nan() || off[0] > 1e-10 * size[0])
    {
        return Err(Error::Value(format!(
            "laplacian must be Hermitian: ||(L - L^H) z|| = {:.1e} ||L z||",
            (off[0] / size[0]).sqrt()
        )));
    }

    rhs(s, &mut a, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, rec.at(Stat::Lipschitz), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    match x_init {
        Some(v) => s.copy(v, x)?,
        None => s.zero(x)?,
    }
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.normal(s, v, out)?;
        s.mix_basis(graph, (e, e), false, plane, v, &mut u)?;
        s.axpby(per(&lam), &u, num(1.0), out)
    };
    let rule = p.rule(S::HOST)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&*x, x_init.is_none()))?;
    cg.advance(s, rule.max_iter, &mut apply, x)?;
    rec.gate(s, &cg.gate)?;
    rec.objective(s, &mut a, (&*x, y), None)?;
    s.mix_basis(graph, (e, e), false, plane, x, &mut u)?;
    s.dot(x, &u, &size)?;
    let half = Coef {
        k: 0.5,
        s: Some(&lam),
    };
    s.map(Op::Mul, per(&size), half, &size)?;
    let j = rec.at(Stat::Objective);
    s.map(Op::Add, per(j), per(&size), j)
}
