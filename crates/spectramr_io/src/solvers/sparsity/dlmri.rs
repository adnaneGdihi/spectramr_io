//! `dlmri`: reconstruction with a dictionary learned from the image itself. Every step codes all
//! overlapping patches with a few atoms, refits the atoms, and solves for the image that agrees with
//! the coded patches and the samples.

use super::coding::Dictionary;
use super::{MAX_SPARSITY, Patches};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::cg::Cg;
use crate::solvers::algo::stop::Rule;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::lowrank::shared::{norm, unconverged};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat, rhs};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, int, value};
use crate::solvers::space::{Coef, Norm, Op, num, per};

const ALTERNATING: Algorithm = Algorithm {
    name: "alternating_minimisation",
    takes: Takes::Nothing,
};

const MODEL: &[ParamSpec] = &[
    int(
        "patch",
        6,
        2.0,
        "Side of the square patches; one starts at every pixel and wraps at the edges.",
    ),
    ParamSpec {
        name: "atoms",
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(4.0),
        doc: "Atoms of the dictionary, a square number of at least patch^2; None takes patch^2.",
    },
    int("sparsity", 7, 1.0, "Atoms per patch at most, up to 16."),
    ParamSpec {
        name: "error",
        ty: Ty::Number,
        default: Default::Number(0.0),
        must: Must::AtLeast(0.0),
        doc: "A patch takes no further atom once the RMS of its residual is at most this share of the \
              largest pixel of the zero-filled image; 0 always takes sparsity atoms.",
    },
    value(
        "nu",
        Default::Number(4.0),
        "The weight of the data against the patches, per pixel and over ||A||^2. Large values hold \
         the samples; lower it for noisy ones.",
    ),
];
const STEPS: &[ParamSpec] = &[
    int("max_iter", 20, 1.0, "Image updates; all are run."),
    int(
        "dictionary_iter",
        1,
        0.0,
        "Dictionary updates before each image update; 0 keeps the cosines.",
    ),
    int(
        "cg_iter",
        10,
        1.0,
        "Conjugate gradient steps of each image update; one coil needs 2.",
    ),
];

pub static META: SolverMeta = SolverMeta {
    name: "dlmri",
    doc: "Dictionary learning reconstruction: min over image, dictionary D and codes a of \
          mean_j ||R_j x - D a_j||^2 + nu ||A x - y||^2 / ||A||^2 with at most sparsity atoms per \
          patch R_j x. Orthogonal matching pursuit for the codes, the method of optimal directions \
          for D (not K-SVD), started from cosines. Learns from the data alone, no training set. \
          Non-convex: the result depends on the start, and it never reports converged.",
    citation: "Ravishankar and Bresler, IEEE Trans Med Imaging 30:1028 (2011); Engan, Aase and \
               Husoy, Proc IEEE ICASSP 5:2443 (1999)",
    family: Family::Nonlinear,
    algorithm: ALTERNATING,
    operator: "sense_cartesian",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[MODEL, STEPS],
    refuse: |s, p| patches(s, p).map(|_| ()),
};

fn patches(s: &Shape, p: &Params) -> Result<Patches> {
    geometry((s.coils.grid.h, s.coils.grid.w), p)
}

fn geometry(plane: (usize, usize), p: &Params) -> Result<Patches> {
    let bad = |what: String| Err(Error::Value(format!("dlmri: {what}")));
    let (side, sparsity) = (p.count("patch")?, p.count("sparsity")?);
    let atoms = p.integer("atoms")?.map_or(side * side, |v| v as usize);
    if side > plane.0.min(plane.1) {
        return bad(format!(
            "patch = {side} does not fit a {} x {} plane",
            plane.0, plane.1
        ));
    }
    if atoms.isqrt().pow(2) != atoms || atoms < side * side {
        return bad(format!(
            "atoms must be a square number of at least patch^2 = {}, got {atoms}",
            side * side
        ));
    }
    if sparsity > MAX_SPARSITY || sparsity > side * side {
        return bad(format!(
            "sparsity must be at most {}, got {sparsity}",
            MAX_SPARSITY.min(side * side)
        ));
    }
    Ok(Patches { plane, side, atoms })
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, grid, y) = (&mut out[0], i.coils.grid, i.y);
    let plane = (grid.h, grid.w);
    let g = geometry(plane, p)?;
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let len = a.image_len();
    let (mut b, mut old, mut want) = (s.vector(len)?, s.vector(len)?, s.vector(len)?);
    rhs(s, &mut a, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    // b / ||A||^2 is the zero-filled image and nu / ||A||^2 the weight of A^H A.
    let (inverse, weight, floor) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    s.map(Op::Div, num(1.0), per(rec.at(Stat::Lipschitz)), &inverse)?;
    s.map(Op::Mul, num(p.number("nu")?), per(&inverse), &weight)?;
    rec.put(s, Stat::Lam, per(&weight))?;
    s.map(Op::Mul, per(rec.at(Stat::DataScale)), per(&inverse), &floor)?;
    s.map(Op::Mul, per(&floor), per(&floor), &floor)?;
    let share = Coef {
        k: p.number("error")?.powi(2) * g.pixels() as f64,
        s: Some(&floor),
    };
    s.map(Op::Add, share, num(0.0), &floor)?;
    match i.x_init {
        Some(v) => s.copy(v, x)?,
        None => {
            s.copy(&b, x)?;
            s.scale(per(&inverse), x)?;
        }
    }
    let mut d = Dictionary::new(s, g)?;
    let mut patch = s.vector(g.pixels() * g.count())?;
    let stop = (p.count("sparsity")?, &floor);
    let inner = Rule::inner(p.count("cg_iter")?);
    let mut cg = Cg::idle(s, len, inner)?;
    let max_iter = p.count("max_iter")?;
    for _ in 0..max_iter {
        s.patches(&g, x, &mut patch)?;
        for _ in 0..p.count("dictionary_iter")? {
            d.code(s, &patch, stop)?;
            d.learn(s, &patch)?;
        }
        d.code(s, &patch, stop)?;
        d.decode(s, &mut patch)?;
        s.overlap(&g, &patch, &mut want)?;
        s.axpby(per(&weight), &b, num(1.0), &mut want)?;
        let mut apply = |s: &S, v: &S::Vector, o: &mut S::Vector| {
            a.normal(s, v, o)?;
            s.axpby(num(1.0), v, per(&weight), o)
        };
        s.copy(x, &mut old)?;
        cg.restart(s, &mut apply, &want, (&old, false))?;
        cg.advance(s, inner.max_iter, &mut apply, x)?;
    }
    rec.objective(s, &mut a, (x, y), None)?;
    // The misfit alone is not what the method minimises.
    rec.put(s, Stat::Objective, num(f64::NAN))?;
    s.axpby(num(-1.0), x, num(1.0), &mut old)?;
    norm(s, &old, rec.at(Stat::Residual))?;
    let size = s.scalars(0.0)?;
    norm(s, x, &size)?;
    let mark = unconverged(s, rec, max_iter, &size)?;
    let r = rec.at(Stat::DataResidual);
    s.map(Op::Add, per(r), per(&mark), r)
}
