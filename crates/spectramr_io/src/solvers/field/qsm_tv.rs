//! `qsm_tv`: `min 1/2 ||M (D chi - phi)||^2 + lam TV(chi)` by ADMM.

use super::dipole::Dipole;
use super::qsm::{B0, VOXEL, kernel, refuse};
use super::tv3::PAIR;
use super::*;
use crate::sample::args::Ty;
use crate::solvers::dynamic::differences::{Axis as DiffAxis, Differences};
use crate::solvers::methods::{Stat, absolute};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::per;
use crate::solvers::splitting::Along;
use crate::solvers::splitting::Set;
use crate::solvers::splitting::admm::{ADMM, Admm, Options};
use crate::solvers::splitting::admm_solve::STOP;
use crate::solvers::splitting::shared::{WEIGHT, buffers, report};
use crate::solvers::splitting::terms::Term;
use crate::solvers::types::Given;

// The dipole's `||A||^2 <= 4/9` is small against the differences': the lane's rho of 0.1 needs six
// times the iterations.
const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "rho",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::Above(0.0),
        doc: "The penalty of the split z = grad chi, relative to the bound of ||A||^2.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(5),
        must: Must::AtLeast(1.0),
        doc: "Warm-started CG steps of each x update.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "qsm_tv",
    needs_phase: PhaseNeed::Sign,
    doc: "Dipole inversion with total variation: min 1/2 ||M (D chi - phi)||^2 + lam sum |grad \
          chi|, the forward differences in index units, periodic, by ADMM; chi is masked and is in \
          the unit of phi. The mean of chi is not determined.",
    citation: "Bilgic et al., Magn Reson Med 72:1444 (2014)",
    algorithm: ADMM,
    operator: "dipole",
    regularisers: &[PAIR],
    required: &[Input::Mask],
    outputs: &[volume("chi", "as_input")],
    signal_model: Some("dipole"),
    convergence: Convergence::Convex,
    params: &[VOXEL, B0, WEIGHT, STEPS, STOP],
    refuse: |s, p| refuse("qsm_tv", s, p),
    ..FIELD
};

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let d = dims(i.coils.grid);
    let n = voxels(d);
    let dipole = s.kernel(d, &kernel(p)?)?;
    let field = real_field(s, "qsm_tv", &i)?;
    let mut a = Dipole::with(s, i.coils.grid, dipole, (&i.mask.0, i.mask.1), false)?;
    let mut b = s.vector(n)?;
    a.adjoint(s, &field, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let lam = s.scalars(0.0)?;
    absolute(s, p.number("lam")?, p, rec.at(Stat::DataScale), &lam)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    let plane = (d[1], d[2]);
    let axes = vec![
        DiffAxis::blocks(d[0], d[1] * d[2], true),
        DiffAxis::side(plane, Along::H, true),
        DiffAxis::side(plane, Along::W, true),
    ];
    let mut term = Differences::new(lam, axes, n)?;
    let terms: &mut [&mut dyn Term<S>] = &mut [&mut term];
    let o = Options {
        rule: p.rule(S::HOST)?,
        rho: p.number("rho")?,
        cg_iter: p.count("cg_iter")?,
        relaxation: 1.0,
    };
    let mut x = s.vector(n)?;
    let lip = rec.at(Stat::Lipschitz);
    let mut f = Admm::start(s, o, n, terms, lip, &b, &x)?;
    f.prepare(s, &mut a, terms)?;
    let mut kx = buffers(s, terms)?;
    let value = s.scalars(0.0)?;
    f.advance(s, o.rule.max_iter, &mut a, terms, &b)?;
    s.copy(&f.x, &mut x)?;
    rec.put(s, Stat::Rho, per(f.rho()))?;
    rec.gate(s, &f.gate)?;
    report(
        s,
        rec,
        &mut a,
        (&x, Given::Kspace(&field)),
        terms,
        (&mut kx, &value),
    )?;
    s.project(Set::Real, None, &mut x)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut x)?;
    s.copy(&x, &mut out[0])
}
