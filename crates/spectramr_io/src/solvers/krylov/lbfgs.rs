//! `lbfgs`: the objective of `nlcg` by the limited-memory BFGS method (Liu and Nocedal 1989).
//!
//! `d = -H g`, `H` the BFGS update of `gamma I` by the last `memory` pairs `s = x - x_old`,
//! `u = g - g_old`, applied by the two-loop recursion; `gamma = <s, u> / <u, u>` of the newest
//! pair. The step is the closed-form one of [`smoothed`](crate::solvers::priors::smoothed), not a
//! line search, so the curvature `<s, u> > 0` is not enforced but follows from convexity. A pair
//! that rounding left without it drops out.

use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, levels_fit};
use crate::solvers::methods::sparse::WEIGHT;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::priors::smoothed::{Direction, SMOOTH, descend};
use crate::solvers::reg::wavelet;
use crate::solvers::space::{Op, Space, neg, num, per};

const LBFGS: Algorithm = Algorithm {
    name: "lbfgs",
    takes: Takes::AnyPair,
};
const STOP: &[ParamSpec] = &stop(200, 1e-3, 1e-6);
const MEMORY: &[ParamSpec] = &[ParamSpec {
    name: "memory",
    ty: Ty::Int,
    default: Default::Int(10),
    must: Must::AtLeast(1.0),
    doc: "Pairs of vectors kept.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "lbfgs",
    doc: "nlcg's problem, compressed-sensing SENSE with a smoothed L1 norm, by limited-memory BFGS: \
          fewer iterations than nlcg for a small smoothing, at 2 memory more vectors.",
    citation: "Liu and Nocedal, Math Program 45:503 (1989); Labat and Idier, J Optim Theory Appl \
               136:43 (2008)",
    family: Family::Nonlinear,
    algorithm: LBFGS,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR],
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
    convergence: Convergence::Convex,
    exact_prox: false,
    draws: false,
    params: &[WEIGHT, SMOOTH, WAVELET, MEMORY, STOP],
    refuse: levels_fit,
};

/// `x - x_old`, `g - g_old`, `1 / <s, u>` (0 for a pair that is left out) and `alpha`.
struct Pair<S: Space> {
    s: S::Vector,
    u: S::Vector,
    rho: S::Scalars,
    alpha: S::Scalars,
}

struct TwoLoop<S: Space> {
    pairs: Vec<Pair<S>>,
    /// The turns made: turn `k >= 1` writes the pair `(k - 1) mod memory`.
    turns: usize,
    g: S::Vector,
    gamma: S::Scalars,
    part: S::Scalars,
}

impl<S: Space> TwoLoop<S> {
    fn new(s: &S, n: usize, memory: usize) -> Result<Self> {
        let pair = |_| {
            Ok(Pair {
                s: s.vector(n)?,
                u: s.vector(n)?,
                rho: s.scalars(0.0)?,
                alpha: s.scalars(0.0)?,
            })
        };
        Ok(TwoLoop {
            pairs: (0..memory).map(pair).collect::<Result<_>>()?,
            turns: 0,
            g: s.vector(n)?,
            gamma: s.scalars(1.0)?,
            part: s.scalars(0.0)?,
        })
    }
}

impl<S: Space> Direction<S> for TwoLoop<S> {
    fn turn(
        &mut self,
        s: &S,
        (g, _): (&S::Vector, &S::Scalars),
        _: &S::Vector,
        step: &S::Scalars,
        d: &mut S::Vector,
    ) -> Result<()> {
        let memory = self.pairs.len();
        let part = &self.part;
        if self.turns > 0 {
            let new = &mut self.pairs[(self.turns - 1) % memory];
            s.axpby(per(step), d, num(0.0), &mut new.s)?;
            s.axpbz(num(1.0), g, num(-1.0), &self.g, &mut new.u)?;
            s.dot(&new.s, &new.u, &new.rho)?;
            s.dot(&new.u, &new.u, part)?;
            s.map(Op::Div, per(&new.rho), per(part), &self.gamma)?;
            s.map(Op::Div, num(1.0), per(&new.rho), &new.rho)?;
            // 1 where the pair is left out.
            s.map(Op::GateOne, per(&self.gamma), per(&new.rho), &self.gamma)?;
        }
        s.copy(g, &mut self.g)?;
        s.axpby(num(-1.0), g, num(0.0), d)?;
        let (kept, last) = (self.turns.min(memory), self.turns);
        // The pairs from the newest to the oldest, then back.
        for k in 0..kept {
            let q = &mut self.pairs[(last - 1 - k) % memory];
            s.dot(&q.s, d, part)?;
            s.map(Op::Mul, per(part), per(&q.rho), &q.alpha)?;
            s.axpby(neg(&q.alpha), &q.u, num(1.0), d)?;
        }
        s.scale(per(&self.gamma), d)?;
        for k in (0..kept).rev() {
            let q = &self.pairs[(last - 1 - k) % memory];
            s.dot(&q.u, d, part)?;
            s.map(Op::Mul, per(part), per(&q.rho), part)?;
            s.map(Op::Sub, per(&q.alpha), per(part), part)?;
            s.axpby(per(part), &q.s, num(1.0), d)?;
        }
        self.turns += 1;
        Ok(())
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let memory = p.count("memory")?;
    descend(s, i, p, out, rec, |s, n| TwoLoop::new(s, n, memory))
}
