//! `b0_tikhonov`: the off-resonance map of a phase difference with a gradient penalty.

use super::medi::weight;
use super::pc::plane;
use super::*;
use crate::sample::args::Ty;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::methods::Stat;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::space::{Op, num, per};
use crate::solvers::splitting::Set;

const STOP: &[ParamSpec] = &stop(100, 1e-4, 1e-6);

const fn number(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc,
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "b0_tikhonov",
    doc: "argmin 1/2 ||W (2 pi delta_te b - phi)||^2 + gamma/2 ||grad b||^2 per plane, b in Hz, phi \
          the phase difference of two echoes delta_te apart (phase growing as +2 pi f t), forward \
          differences with zero past the edge, by conjugate gradients. W is the mask times the \
          square root of weights, over its peak. gan_mri's estimate_b0_tikhonov has t_shift = \
          -delta_te and the same gamma.",
    citation: "Funai et al., IEEE Trans Med Imaging 27:1484 (2008)",
    algorithm: CG,
    required: &[],
    coupled: &[],
    optional: &[Input::Mask, Input::Weights],
    outputs: &[plane("b0")],
    signal_model: Some("offres_phase"),
    convergence: Convergence::LinearSystem,
    params: &[
        &[
            number("delta_te", "The echo spacing, ms."),
            number(
                "gamma",
                "The weight of the gradient penalty; gan_mri uses 2e-10 to 4e-8.",
            ),
        ],
        STOP,
    ],
    ..FIELD
};

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let n = voxels(dims(g));
    let plane = (g.h, g.w);
    let alpha = 2.0 * std::f64::consts::PI * p.number("delta_te")? * 1e-3;
    let gamma = p.number("gamma")?;
    let phase = real_data(s, "b0_tikhonov", &i)?;
    let w = weight(s, "b0_tikhonov", &i)?;
    let mut w2 = s.vector(n)?;
    s.copy(&w, &mut w2)?;
    s.project(Set::Demodulated, Some(&w), &mut w2)?;
    let mut rhs = s.vector(n)?;
    s.copy(&w2, &mut rhs)?;
    s.project(Set::Modulus, Some(&phase), &mut rhs)?;
    s.scale(num(alpha), &mut rhs)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        s.copy(&w2, out)?;
        s.project(Set::Modulus, Some(v), out)?;
        s.scale(num(alpha * alpha), out)?;
        s.laplacian(plane, true, num(gamma), v, out)
    };
    let rule = p.rule(S::HOST)?;
    let mut b = s.vector(n)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &rhs, (&b, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut b)?;
    rec.gate(s, &cg.gate)?;
    // The objective: 1/2 ||W (alpha b - phi)||^2 + gamma/2 <b, D^H D b>.
    let (mut r, fit, smooth) = (s.vector(n)?, s.scalars(0.0)?, s.scalars(0.0)?);
    s.copy(&phase, &mut r)?;
    s.axpby(num(alpha), &b, num(-1.0), &mut r)?;
    let mut weighted = s.vector(n)?;
    s.copy(&w, &mut weighted)?;
    s.project(Set::Modulus, Some(&r), &mut weighted)?;
    s.dot(&weighted, &weighted, &fit)?;
    s.zero(&mut r)?;
    s.laplacian(plane, true, num(1.0), &b, &mut r)?;
    s.dot(&b, &r, &smooth)?;
    let value = rec.at(Stat::Objective);
    s.map(Op::Mul, num(0.5 * gamma), per(&smooth), value)?;
    s.map(Op::Mul, num(0.5), per(&fit), &fit)?;
    s.map(Op::Add, per(value), per(&fit), value)?;
    s.copy(&b, &mut out[0])
}
