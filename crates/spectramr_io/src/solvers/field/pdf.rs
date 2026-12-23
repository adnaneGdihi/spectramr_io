//! `pdf`: projection onto dipole fields (Liu 2011). The background field of a region is the field
//! of sources outside it: `argmin 1/2 ||W (D (1 - M) chi - phi)||^2` by conjugate gradients, and
//! `local = M (phi - D (1 - M) chi)`.

use super::dipole::Dipole;
use super::qsm::{B0, VOXEL, kernel, refuse};
use super::*;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::ops::Operator;
use crate::solvers::params::{ParamSpec, Params, stop};
use crate::solvers::space::per;

const STOP: &[ParamSpec] = &stop(50, 1e-3, 1e-6);

pub static META: SolverMeta = SolverMeta {
    name: "pdf",
    doc: "Background field removal by projection onto the dipole fields of sources outside the \
          mask, periodic on the volume (pad beforehand if the mask nears the faces). weights weigh \
          the squared error, as the magnitude squared would; a voxel of weight 0 leaves the region.",
    citation: "Liu et al., NMR Biomed 24:1129 (2011)",
    algorithm: CG,
    operator: "dipole",
    optional: &[Input::Weights],
    outputs: &[volume("local_field", "as_input")],
    signal_model: Some("dipole"),
    convergence: Convergence::LinearSystem,
    params: &[VOXEL, B0, STOP],
    refuse: |s, p| refuse("pdf", s, p),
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
    let plane = i.coils.grid.plane();
    let k = kernel(d, p)?;
    let mask = (&i.mask.0, i.mask.1);
    let weighted = real_field(s, "pdf", &i)?;
    let mut ones = s.vector(n)?;
    s.pixel(Pixel::Set(num(1.0)), i.y.kspace()?, &mut ones)?;
    let mut exterior = s.vector(n)?;
    s.pixel(Pixel::Outside(mask.0, mask.1, plane), &ones, &mut exterior)?;
    let exterior = total(s, i.coils.grid, &exterior)?;
    let what = "no voxel outside its mask, so no source of a background field";
    refuse_zero(s, "pdf", what, &exterior)?;
    let mut a = Dipole::new(s, i.coils.grid, &k, mask, true)?;
    let mut b = s.vector(n)?;
    a.adjoint(s, &weighted, &mut b)?;
    let mut chi = s.vector(n)?;
    let mut field = s.vector(n)?;
    let weights: Vec<f32> = k.iter().map(|&v| v as f32).collect();
    let weights = s.weights(&weights)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| a.normal(s, v, out);
    let rule = p.rule(S::HOST)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&chi, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut chi)?;
    rec.gate(s, &cg.gate)?;
    // In float32 the recurrence of this semidefinite system drifts from the residual of `chi`, so
    // the reported one is recomputed.
    apply(s, &chi, &mut field)?;
    s.axpby(num(-1.0), &field, num(1.0), &mut b)?;
    let left = s.scalars(0.0)?;
    s.dot(&b, &b, &left)?;
    let residual = rec.at(Stat::Residual);
    s.map(Op::Div, per(&left), per(&cg.gate.reference2), residual)?;
    s.map(Op::Sqrt, per(residual), num(0.0), residual)?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut field)?;
    rec.objective(s, &mut a, (&chi, &field), None)?;
    // The dipole field of the sources, everywhere; what is left inside the mask is local.
    let outside =
        |x: &S::Vector, y: &mut S::Vector| s.pixel(Pixel::Outside(mask.0, mask.1, plane), x, y);
    outside(&chi, &mut b)?;
    s.vfilter(d, &weights, &mut b)?;
    s.axpby(num(-1.0), &b, num(1.0), &mut field)?;
    outside(&field, &mut b)?;
    s.axpby(num(-1.0), &b, num(1.0), &mut field)?;
    s.pixel(Pixel::Real, &field, &mut out[0])
}
