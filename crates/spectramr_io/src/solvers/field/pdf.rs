//! `pdf`: projection onto dipole fields (Liu 2011). The background field of a region is the field
//! of sources outside it: `argmin 1/2 ||W (D (1 - M) chi - phi)||^2` by conjugate gradients, and
//! `local = M (phi - D (1 - M) chi)`.

use super::dipole::Dipole;
use super::qsm::{B0, VOXEL, kernel, refuse};
use super::*;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::ops::Operator;
use crate::solvers::params::{ParamSpec, Params, stop};

// The dipole fit regularises by iteration count. Past about 20 steps float32 CG leaves float64 by
// percents of the map (loss of orthogonality) and the error against a known field does not fall.
const STOP: &[ParamSpec] = &stop(30, 0.1, 1e-6);

pub static META: SolverMeta = SolverMeta {
    name: "pdf",
    doc: "Background field removal by projection onto the dipole fields of sources outside the \
          mask, periodic on the volume (pad beforehand if the mask nears the faces). weights weigh \
          the squared error, as the magnitude squared would; a voxel of weight 0 leaves the region. \
          CG stops early by default (tol 0.1, 30 steps). A tighter tol or more steps leave that \
          range: from about step 20 the float32 map drifts from float64 CG, on CPU and CUDA \
          alike, by 1 to 8% of its peak at 50 steps, and the error against a known field stays.",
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
    // The system is real. Roundoff in the imaginary part grows in CG on this semidefinite operator
    // and would count in a residual that the output does not have, so both sides drop it.
    let mut complex = s.vector(n)?;
    a.adjoint(s, &weighted, &mut complex)?;
    s.pixel(Pixel::Real, &complex, &mut b)?;
    let mut chi = s.vector(n)?;
    let mut field = s.vector(n)?;
    let weights: Vec<f32> = k.iter().map(|&v| v as f32).collect();
    let weights = s.weights(&weights)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.normal(s, v, &mut complex)?;
        s.pixel(Pixel::Real, &complex, out)
    };
    let rule = p.rule(S::HOST)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&chi, true))?;
    cg.advance(s, rule.max_iter, &mut apply, &mut chi)?;
    rec.gate(s, &cg.gate)?;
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
