//! `os_l1_wavelet`: the wavelet-L1 problem of `l1_wavelet` by proximal gradient steps on one block
//! of coils at a time, `f = sum_b f_b`, `f_b = 1/2 ||A_b x - y_b||^2`.
//!
//! Ordered subsets (Hudson and Larkin 1994) take `B grad f_b` for the whole gradient, block after
//! block; the iterates then circle the minimum at a distance that grows with the disagreement of
//! the blocks. SAGA (Defazio, Bach and Lacoste-Julien 2014) draws the block and corrects its
//! gradient by the last one seen of it: `B (grad f_b - g_b) + sum g`, which vanishes at the
//! minimum, so it converges. One iteration is `B` blocks, about one `A^H A`.
//!
//! Test: the gradient mapping of the whole problem at the iterate, `L ||x - prox(x - grad f / L)||
//! <= tol ||A^H y||`.

use super::blocks::{BLOCKS, Blocks, Draws, SEED, count};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, bank, levels_fit};
use crate::solvers::methods::sparse::WEIGHT;
use crate::solvers::methods::{Inputs, Record, Stat, absolute};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::reg::Prox;
use crate::solvers::reg::wavelet::{self, L1Wavelet};
use crate::solvers::space::{Norm, Op, Space, neg, num, per};

const SUBSETS: Algorithm = Algorithm {
    name: "ordered_subsets",
    takes: Takes::ExactProx,
};
const STOP: &[ParamSpec] = &stop(100, 1e-3, 1e-6);
const ORDER: &[ParamSpec] = &[
    ParamSpec {
        name: "correction",
        ty: Ty::Text,
        default: Default::Text("saga"),
        must: Must::OneOf(&["saga", "none"]),
        doc: "saga draws the blocks and converges to the minimum, with one image kept per block; \
              none is ordered subsets, in turn and with a step 3 times as long, which stalls near \
              it and does not reach a small tol.",
    },
    BLOCKS,
    SEED,
];

pub static META: SolverMeta = SolverMeta {
    name: "os_l1_wavelet",
    doc: "l1_wavelet's problem by stochastic (SAGA) or ordered-subset proximal gradient steps on \
          blocks of coils. It pays in the first iterations with many coils; to a tight tolerance \
          l1_wavelet is faster.",
    citation: "Defazio, Bach and Lacoste-Julien, NeurIPS 27:1646 (2014); Hudson and Larkin, IEEE \
               Trans Med Imaging 13:601 (1994)",
    family: Family::Proximal,
    algorithm: SUBSETS,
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
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: true,
    params: &[WEIGHT, WAVELET, ORDER, STOP],
    refuse: |c, p| {
        count("os_l1_wavelet", p, c.coils.coils)?;
        levels_fit(c, p)
    },
};

/// A block's `A_b^H y_b` and, for SAGA, its last gradient.
struct Part<S: Space> {
    b: S::Vector,
    seen: Option<S::Vector>,
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, y, g) = (&mut out[0], i.y.kspace()?, i.coils.grid);
    let (plane, n) = ((g.h, g.w), g.n());
    let blocks = count(META.name, p, i.coils.coils)?;
    let mut a = Blocks::new(s, i.coils, i.maps.as_ref(), i.mask, blocks)?;
    let mut b = s.vector(n)?;
    a.rhs(s, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let scale = rec.at(Stat::DataScale);
    s.measure(Norm::Peak, plane, (0, 0), &b, scale)?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, scale, &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    let coarse = p.flag("threshold_approximation")?;
    let mut r = L1Wavelet::new(s, lam, bank(p)?, plane, n, coarse)?;
    s.copy(i.x_init.unwrap_or(&b), x)?;

    let saga = p.text("correction")? == "saga";
    let (step, size, spare) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    let whole = s.scalars(0.0)?;
    let (mut v, mut old, mut sum) = (s.vector(n)?, s.vector(n)?, s.vector(n)?);
    let mut parts = Vec::with_capacity(blocks);
    for k in 0..blocks {
        let mut data = s.vector(a.data_len(k))?;
        let mut own = Part::<S> {
            b: s.vector(n)?,
            seen: None,
        };
        a.cut(s, k, y, &mut data)?;
        a.adjoint(s, k, &data, &mut own.b)?;
        a.bound_of(s, k, (&size, &spare))?;
        s.map(Op::Max, per(&step), per(&size), &step)?;
        if saga {
            let mut seen = s.vector(n)?;
            a.normal(s, k, x, &mut seen)?;
            s.axpby(num(-1.0), &own.b, num(1.0), &mut seen)?;
            s.axpby(num(1.0), &seen, num(1.0), &mut sum)?;
            own.seen = Some(seen);
        }
        parts.push(own);
    }
    // 1 / (B max L_b), a third of it for SAGA.
    let share = blocks as f64 * if saga { 3.0 } else { 1.0 };
    s.map(Op::Mul, per(&step), num(share), &step)?;
    s.map(Op::Div, num(1.0), per(&step), &step)?;
    let lip = rec.at(Stat::Lipschitz);
    s.map(Op::Div, num(1.0), per(lip), &whole)?;
    // The step of the gradient mapping that is reported, not of the iteration.
    rec.put(s, Stat::Step, per(&whole))?;

    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    s.dot(&b, &b, &gate.reference2)?;
    let mut draws = Draws::new(META.name, p)?;
    for _ in 0..gate.left(rule.max_iter) {
        for turn in 0..blocks {
            let k = match saga {
                true => draws.next()? as usize % blocks,
                false => turn,
            };
            let own = &mut parts[k];
            a.normal(s, k, x, &mut v)?;
            s.axpby(num(-1.0), &own.b, num(1.0), &mut v)?;
            s.copy(x, &mut old)?;
            if let Some(seen) = &mut own.seen {
                // seen = grad - seen; the step is along B (grad - seen) + sum.
                s.axpby(num(1.0), &v, num(-1.0), seen)?;
                s.axpby(neg(&step), &sum, num(1.0), x)?;
                s.map(Op::Mul, per(&step), num(blocks as f64), &size)?;
                s.axpby(neg(&size), seen, num(1.0), x)?;
                s.axpby(num(1.0), seen, num(1.0), &mut sum)?;
                s.copy(&v, seen)?;
            } else {
                s.map(Op::Mul, per(&step), num(blocks as f64), &size)?;
                s.axpby(neg(&size), &v, num(1.0), x)?;
            }
            r.prox(s, &step, x)?;
            s.hold(&gate.active, &old, x)?;
        }
        if gate.due_next() {
            Operator::normal(&mut a, s, x, &mut v)?;
            s.relax(&whole, x, &b, &mut v)?;
            r.prox(s, &whole, &mut v)?;
            s.dot_diff((x, &v), (x, &v), &size)?;
            s.map(Op::Mul, per(&size), per(lip), &size)?;
            s.map(Op::Mul, per(&size), per(lip), &size)?;
            gate.sized(s, &size, &spare)?;
        }
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    rec.gate(s, &gate)?;
    rec.objective(s, &mut a, (&*x, y), Some(&mut r))
}
