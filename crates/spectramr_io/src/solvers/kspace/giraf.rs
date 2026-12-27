//! `giraf`: iteratively reweighted least squares on the block-Toeplitz matrix of k-space whose
//! windows wrap at the edges (GIRAF). The Gram matrix of that matrix is read off a few DFTs, and
//! the penalty of each step is a pixelwise coil matrix between two DFTs ([`super::pruno`]'s, with
//! the reweighted Gram matrix in the place of its projector), so the lifted matrix is never formed.
//!
//! Step `n` minimises `1/2 ||M x - y||^2 + lam C_p tr(H T(x)^H T(x))`, with `C_p = p / 2`
//! (`1/2` at `p = 0`) and `H = ((G + e_n I) / top)^(p/2 - 1)`, `G = T^H T` of the last iterate and
//! `top` the largest eigenvalue of the first. At `lam = 0` the samples are held and the unsampled
//! values minimise the trace.

use super::super::algo::cg::Cg;
use super::super::algo::stop::Rule;
use super::super::algo::{Algorithm, Takes};
use super::super::check::Shape;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coef, Op, num, per};
use super::KSPACE;
use super::lifted::Penalty;
use super::nullspace::Ops;
use super::spirit::kernels_fit;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::lowrank::shared::{norm, unconverged};
use crate::solvers::methods::{Inputs, Record, Stat};

const IRLS: Algorithm = Algorithm {
    name: "structured_irls",
    takes: Takes::Nothing,
};

const PENALTY: &[ParamSpec] = &[
    ParamSpec {
        name: "kernel",
        ty: Ty::Int,
        default: Default::Int(6),
        must: Must::AtLeast(2.0),
        doc: "Side of the square window.",
    },
    ParamSpec {
        name: "lifting",
        ty: Ty::Text,
        default: Default::Text("coils"),
        must: Must::OneOf(&["coils", "gradient"]),
        doc: "coils: the windows of k-space itself, low rank through the coils, a smooth phase or \
              a small support. gradient: those of k-space times k_h and times k_w, for a \
              piecewise constant image, k / N along each axis: differences per pixel, so pixels are \
              taken as square. The sample at the centre is not penalised.",
    },
    ParamSpec {
        name: "p",
        ty: Ty::Number,
        default: Default::Number(0.0),
        must: Must::AtLeast(0.0),
        doc: "The Schatten exponent, 0 to 1. 0 is the log determinant, a surrogate of the rank; 1 \
              the nuclear norm, the convex case.",
    },
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Number(0.0),
        must: Must::AtLeast(0.0),
        doc: "The weight of the penalty, in units of the data. 0 holds the samples; for noisy \
              samples try 1e-6 to 1e-3. Its effect carries a factor p for p > 0 and 1 at p = 0, so \
              lam at p = 0 acts as lam / p at a small p.",
    },
];
const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "max_iter",
        ty: Ty::Int,
        default: Default::Int(20),
        must: Must::AtLeast(1.0),
        doc: "Sets of weights; all are run.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Conjugate gradient steps for each set of weights.",
    },
    ParamSpec {
        name: "epsilon",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(FLOOR),
        doc: "The first e_n over top; singular values under its square root count as noise.",
    },
    ParamSpec {
        name: "decay",
        ty: Ty::Number,
        default: Default::Number(1.2),
        must: Must::AtLeast(1.0),
        doc: "e_n is divided by this after every set.",
    },
    ParamSpec {
        name: "epsilon_min",
        ty: Ty::Number,
        default: Default::Number(FLOOR),
        must: Must::AtLeast(FLOOR),
        doc: "The last e_n over top, for noisy samples about their noise; at least 1e-6, under \
              which single precision does not resolve the Gram matrix.",
    },
];

/// The least `e_n / top`: the Gram matrix comes from complex64 DFTs.
const FLOOR: f64 = 1e-6;

pub static META: SolverMeta = SolverMeta {
    name: "giraf",
    doc: "GIRAF: completion of k-space whose block-Toeplitz matrix has low rank, by reweighted \
          least squares with a Gram matrix from DFTs. The windows wrap at the k-space edges. \
          Several coils enter side by side, as in sake. It runs all its steps and never reports \
          converged.",
    citation: "Ongie & Jacob, IEEE Trans Comput Imaging 3:535 (2017)",
    family: Family::StructuredLowRank,
    algorithm: IRLS,
    operator: "sampling",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "lifting=coils: below the coil count without calibration lines; lifting=gradient: \
                  no coil limit, the edges of the image must be few for the samples",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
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
    params: &[PENALTY, STEPS],
    refuse,
};

fn refuse(shape: &Shape, p: &Params) -> Result<()> {
    let (c, k) = (shape.coils, p.count("kernel")?);
    let side = c.grid.h.min(c.grid.w);
    // Wider, several window differences would fold onto one position.
    if 2 * k - 1 > side {
        return Err(Error::Value(format!(
            "giraf: kernel = {k} needs a plane of at least {0} x {0}, got {1} x {2}",
            2 * k - 1,
            c.grid.h,
            c.grid.w
        )));
    }
    for (name, most) in [("p", 1.0), ("epsilon", 1.0)] {
        let v = p.number(name)?;
        if v > most {
            return Err(Error::Value(format!(
                "giraf: {name} must be at most {most}, got {v}"
            )));
        }
    }
    if p.number("epsilon_min")? > p.number("epsilon")? {
        return Err(Error::Value(
            "giraf: epsilon_min must be at most epsilon".into(),
        ));
    }
    kernels_fit("giraf", c)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (c, mask) = (i.coils, (&i.mask.0, i.mask.1));
    let (lam, power) = (p.number("lam")?, p.number("p")?);
    let (q, held) = (1.0 - 0.5 * power, lam == 0.0);
    let len = c.data();
    let mut data = s.vector(len)?;
    s.copy(i.y.kspace()?, &mut data)?;
    s.weigh(&c, mask, &mut data)?;
    let others: Vec<f32> = i.geometry.iter().map(|v| 1.0 - v).collect();
    let free = (s.weights(&others)?, i.mask.1);
    let mut a = Penalty::new(
        s,
        c,
        p.count("kernel")?,
        p.text("lifting")? == "gradient",
        q != 1.0,
    )?;
    // The unknown is the unsampled part when the samples are held, else all of k-space.
    let (mut z, mut b, mut old) = (s.vector(len)?, s.vector(len)?, s.vector(len)?);
    let mut own = s.vector(if held { 0 } else { len })?;
    s.copy(&data, x)?;
    if !held {
        s.copy(&data, &mut z)?;
    }
    let inner = Rule::inner(p.count("cg_iter")?);
    let mut cg = Cg::idle(s, len, inner)?;
    let max_iter = p.count("max_iter")?;
    let mut e = p.number("epsilon")?;
    for it in 0..max_iter {
        a.lift(s, x)?;
        a.reweigh(s, it == 0, e, q)?;
        // The gradient of C_p tr(H T^H T) is 2 C_p times what `gradient` returns.
        let weight: Coef<S::Scalars> =
            num(lam * if power == 0.0 { 1.0 } else { power } * e.powf(-q));
        if held {
            a.gradient(s, &data, &mut b)?;
            s.weigh(&c, (&free.0, free.1), &mut b)?;
            s.scale(num(-1.0), &mut b)?;
        } else {
            s.copy(&data, &mut b)?;
        }
        let mut apply = |s: &S, v: &S::Vector, o: &mut S::Vector| {
            a.gradient(s, v, o)?;
            if held {
                return s.weigh(&c, (&free.0, free.1), o);
            }
            s.copy(v, &mut own)?;
            s.weigh(&c, mask, &mut own)?;
            s.axpby(num(1.0), &own, weight, o)
        };
        cg.restart(s, &mut apply, &b, (&z, false))?;
        cg.advance(s, inner.max_iter, &mut apply, &mut z)?;
        s.copy(x, &mut old)?;
        s.copy(&z, x)?;
        if held {
            s.axpby(num(1.0), &data, num(1.0), x)?;
        }
        e = (e / p.number("decay")?).max(p.number("epsilon_min")?);
    }
    s.axpby(num(-1.0), x, num(1.0), &mut old)?;
    norm(s, &old, rec.at(Stat::Residual))?;
    let size = s.scalars(0.0)?;
    norm(s, x, &size)?;
    let mark = unconverged(s, rec, max_iter, &size)?;
    s.copy(x, &mut old)?;
    s.weigh(&c, mask, &mut old)?;
    s.axpby(num(-1.0), &data, num(1.0), &mut old)?;
    let r = rec.at(Stat::DataResidual);
    norm(s, &old, r)?;
    norm(s, &data, &size)?;
    s.map(Op::Div, per(r), per(&size), r)?;
    s.map(Op::Add, per(r), per(&mark), r)
}
