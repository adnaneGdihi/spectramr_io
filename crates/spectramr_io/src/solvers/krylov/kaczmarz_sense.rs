//! `kaczmarz_sense`: Kaczmarz's method, the algebraic reconstruction technique (ART), on blocks of
//! coils in a fixed order (Elfving 1980).
//!
//! The regularised problem is the least norm solution of the consistent system
//! `A x + sqrt(mu) v = y` (Herman 1980), `v` the scaled residual. A visit of block `b`, with
//! `d = y_b - A_b x - sqrt(mu) v_b` and `g = w / (||A_b||^2 + mu)`, is
//! `x += g A_b^H d`, `v_b += g sqrt(mu) d`. From `x = x_ref`, `v = 0` it tends to the minimiser
//! `cg_sense` finds, for any relaxation `0 < w < 2`. One iteration visits every block once.
//!
//! Test: `||A^H y + mu x_ref - (A^H A + mu) x|| <= tol ||A^H y||` after a sweep.

use super::blocks::{BLOCKS, Blocks, count};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::WEIGHT;
use crate::solvers::methods::{Inputs, Record, Stat, absolute};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::reg::l2;
use crate::solvers::space::{Coef, Op, Space, num, per};

const KACZMARZ: Algorithm = Algorithm {
    name: "kaczmarz",
    takes: Takes::Quadratic,
};
const STOP: &[ParamSpec] = &stop(200, 1e-4, 1e-6);
const SWEEP: &[ParamSpec] = &[
    ParamSpec {
        name: "relaxation",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::Above(0.0),
        doc: "Below 2: the share of each block's step.",
    },
    BLOCKS,
];

pub static META: SolverMeta = SolverMeta {
    name: "kaczmarz_sense",
    doc: "cg_sense's problem by block Kaczmarz (ART), one block of coils after another in a fixed \
          order. A sweep costs one iteration of cg_sense, which needs fewer; a few sweeps with \
          mu = 0 regularise by stopping early.",
    citation: "Kaczmarz, Bull Acad Pol Sci Lett A 35:355 (1937); Gordon, Bender and Herman, J Theor \
               Biol 29:471 (1970); Elfving, Numer Math 35:1 (1980)",
    family: Family::LinearLs,
    algorithm: KACZMARZ,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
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
    optional: &[Input::Weights, Input::ReferenceImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, SWEEP, STOP],
    refuse: |c, p| {
        count("kaczmarz_sense", p, c.coils.coils)?;
        match p.number("relaxation")? {
            v if v < 2.0 => Ok(()),
            v => Err(Error::Value(format!(
                "kaczmarz_sense: relaxation must be below 2, got {v}"
            ))),
        }
    },
};

/// What a visit of one block reads and writes.
struct Part<S: Space> {
    /// `M y_b`.
    y: S::Vector,
    v: S::Vector,
    /// `g`, and `g sqrt(mu)`.
    step: S::Scalars,
    share: S::Scalars,
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let y = i.y.kspace()?;
    let blocks = count(META.name, p, i.coils.coils)?;
    let mut a = Blocks::new(s, i.coils, i.maps.as_ref(), i.mask, blocks)?;
    let n = a.image_len();
    rec.norm2(s, &mut a, None)?;
    let (mu, root) = (s.scalars(0.0)?, s.scalars(0.0)?);
    absolute(s, p.number("mu")?, p, rec.at(Stat::Lipschitz), &mu)?;
    rec.put(s, Stat::Lam, per(&mu))?;
    s.map(Op::Sqrt, per(&mu), num(0.0), &root)?;
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    let (size, spare) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let mut parts = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let len = a.data_len(b);
        let mut k = Part::<S> {
            y: s.vector(len)?,
            v: s.vector(len)?,
            step: s.scalars(0.0)?,
            share: s.scalars(0.0)?,
        };
        a.cut(s, b, y, &mut k.y)?;
        a.bound_of(s, b, (&size, &spare))?;
        s.map(Op::Add, per(&size), per(&mu), &size)?;
        s.map(Op::Div, num(p.number("relaxation")?), per(&size), &k.step)?;
        s.map(Op::Mul, per(&k.step), per(&root), &k.share)?;
        parts.push(k);
    }
    let (mut image, mut target) = (s.vector(n)?, s.vector(n)?);
    a.rhs(s, y, &mut target)?;
    s.dot(&target, &target, &gate.reference2)?;
    match i.x_ref {
        Some(r) => {
            s.copy(r, x)?;
            s.axpby(per(&mu), r, num(1.0), &mut target)?;
        }
        None => s.zero(x)?,
    }
    let turned = Coef {
        k: -1.0,
        s: Some(&root),
    };
    for _ in 0..gate.left(rule.max_iter) {
        for (b, k) in parts.iter_mut().enumerate() {
            // d in the block's own buffer; an item that has ended moves no more.
            let d = a.forward(s, b, x)?;
            s.axpby(num(1.0), &k.y, num(-1.0), d)?;
            s.axpby(turned, &k.v, num(1.0), d)?;
            s.axpby(per(&k.share), d, num(1.0), &mut k.v)?;
            a.home(s, b, 1, &mut image)?;
            s.map(Op::Gate, per(&k.step), per(&gate.active), &spare)?;
            s.axpby(per(&spare), &image, num(1.0), x)?;
        }
        if gate.due_next() {
            Operator::normal(&mut a, s, x, &mut image)?;
            s.axpby(per(&mu), x, num(1.0), &mut image)?;
            s.axpby(num(-1.0), &target, num(1.0), &mut image)?;
            s.dot(&image, &image, &size)?;
            gate.sized(s, &size, &spare)?;
        }
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    rec.gate(s, &gate)?;
    rec.objective(s, &mut a, (&*x, y), None)?;
    s.copy(x, &mut image)?;
    if let Some(r) = i.x_ref {
        s.axpby(num(-1.0), r, num(1.0), &mut image)?;
    }
    rec.quadratic(s, (0.5, &mu), (&image, &image))
}
