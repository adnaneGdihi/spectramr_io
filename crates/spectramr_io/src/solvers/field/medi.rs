//! `medi`: `min 1/2 ||W (exp(i D chi) - exp(i phi))||^2 + lam sum |M_e grad chi|` by
//! Gauss-Newton with lagged diffusivity (Liu 2012).

use super::dipole::Dipole;
use super::qsm::{B0, VOXEL, kernel, refuse};
use super::tv3::difference;
use super::*;
use crate::sample::args::Ty;
use crate::solvers::algo::cg::Cg;
use crate::solvers::algo::stop::Rule;
use crate::solvers::methods::Stat;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Coef, Op, neg, per};
use crate::solvers::splitting::Set;

const fn number(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Above(0.0),
        doc,
    }
}

const fn count(name: &'static str, default: i64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Int,
        default: Default::Int(default),
        must: Must::AtLeast(1.0),
        doc,
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "medi",
    doc: "Nonlinear dipole inversion with edge preservation: 1/2 ||W (exp(i D chi) - exp(i phi))||^2 \
          + lam sum |M_e grad chi|, phi in radians and possibly wrapped, chi in radians. W is the mask times \
          the square root of weights (pass the magnitude squared), over its peak; M_e drops the differences across the faces \
          where |grad W| is above edge times its mean; chi is 0 where W is. outer Gauss-Newton steps with lagged \
          diffusivity, inner conjugate gradients; the outer count is fixed and nothing is claimed \
          converged. The mean of chi is not determined.",
    citation: "Liu et al., Magn Reson Med 68:1654 (2012)",
    operator: "dipole",
    required: &[Input::Mask],
    optional: &[Input::Weights],
    outputs: &[volume("chi", "rad")],
    signal_model: Some("dipole"),
    params: &[
        VOXEL,
        B0,
        &[
            ParamSpec {
                name: "lam",
                ty: Ty::Number,
                default: Default::Required,
                must: Must::Above(0.0),
                doc: "The weight of the edge-masked total variation; try 0.0001 to 0.01.",
            },
            number(
                "edge",
                2.0,
                "A face is an edge when |grad W| exceeds this times its mean.",
            ),
            number(
                "eps",
                1e-6,
                "The smoothing of |x| as sqrt(x^2 + eps), in chi units squared.",
            ),
            count("outer", 10, "Gauss-Newton steps, at most 100."),
            count("cg_iter", 20, "Conjugate-gradient steps of each."),
        ],
    ],
    refuse: |s, p| {
        refuse("medi", s, p)?;
        if p.count("outer")? > 100 {
            return Err(Error::Value("medi: needs outer <= 100".into()));
        }
        Ok(())
    },
    ..FIELD
};

/// The buffers of the linearised problem.
struct System<S: crate::solvers::Backend> {
    dims: Dims,
    /// `W`, `W^2` and, per axis, `M_e`.
    w: S::Vector,
    w2: S::Vector,
    edges: [S::Vector; 3],
    /// `M_e^2 / |M_e grad chi|` of the current step.
    weight: [S::Vector; 3],
    /// Scratch: a difference, a product, the sum over the axes, `D v` and a dipole image.
    step: S::Vector,
    product: S::Vector,
    sum: S::Vector,
    image: S::Vector,
    back: S::Vector,
}

/// `y = a b` elementwise for a real and nonnegative `a`.
fn times<S: crate::solvers::Backend>(
    s: &S,
    a: &S::Vector,
    b: &S::Vector,
    y: &mut S::Vector,
) -> Result<()> {
    s.copy(a, y)?;
    s.project(Set::Modulus, Some(b), y)
}

impl<S: crate::solvers::Backend> System<S> {
    /// `out += a sum_axis D^H (weight D v)`.
    fn regulariser(
        &mut self,
        s: &S,
        a: Coef<S::Scalars>,
        v: &S::Vector,
        out: &mut S::Vector,
    ) -> Result<()> {
        for axis in 0..3 {
            difference(
                s,
                self.dims,
                (axis, false),
                false,
                (v, 0),
                (&mut self.step, 0),
            )?;
            times(s, &self.weight[axis], &self.step, &mut self.product)?;
            let (x, y) = ((&self.product, 0), (&mut self.sum, 0));
            difference(s, self.dims, (axis, true), axis > 0, x, y)?;
        }
        s.axpby(a, &self.sum, num(1.0), out)
    }

    /// `out = D W^2 D v + lam R v`.
    fn normal(
        &mut self,
        s: &S,
        d: &Dipole<S>,
        lam: &S::Scalars,
        v: &S::Vector,
        out: &mut S::Vector,
    ) -> Result<()> {
        d.field_of(s, v, &mut self.image)?;
        times(s, &self.w2, &self.image, &mut self.back)?;
        d.field_of(s, &self.back, out)?;
        self.regulariser(s, per(lam), v, out)?;
        s.project(Set::Real, None, out)
    }

    /// The weights of the current `chi`: `M_e^2 / sqrt(sum (M_e D chi)^2 + eps)`.
    fn reweigh(&mut self, s: &S, chi: &S::Vector, eps: f64) -> Result<()> {
        s.pixel(Pixel::Set(num(eps)), chi, &mut self.sum)?;
        for axis in 0..3 {
            difference(
                s,
                self.dims,
                (axis, false),
                false,
                (chi, 0),
                (&mut self.step, 0),
            )?;
            times(s, &self.edges[axis], &self.step, &mut self.product)?;
            s.copy(&self.product, &mut self.step)?;
            s.project(Set::Demodulated, Some(&self.step), &mut self.product)?;
            s.axpby(num(1.0), &self.product, num(1.0), &mut self.sum)?;
        }
        s.project(Set::InverseRoot, None, &mut self.sum)?;
        for axis in 0..3 {
            times(s, &self.edges[axis], &self.sum, &mut self.weight[axis])?;
            times(s, &self.edges[axis], &self.weight[axis], &mut self.product)?;
            s.copy(&self.product, &mut self.weight[axis])?;
        }
        Ok(())
    }
}

/// `W`: the mask times the square root of any weights, over its peak.
pub(super) fn weight<S: crate::solvers::Backend>(
    s: &S,
    name: &str,
    i: &Inputs<S>,
) -> Result<S::Vector> {
    let n = voxels(dims(i.coils.grid));
    let mut w = s.vector(n)?;
    s.pixel(Pixel::Set(num(1.0)), i.y.kspace()?, &mut w)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut w)?;
    let (peak, inverse) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &w, &peak)?;
    refuse_zero(s, name, "no weight inside its mask", &peak)?;
    s.map(Op::Div, num(1.0), per(&peak), &inverse)?;
    s.scale(per(&inverse), &mut w)?;
    Ok(w)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let d = dims(i.coils.grid);
    let n = voxels(d);
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let k = kernel(s, d, p)?;
    let field = real_data(s, "medi", &i)?;
    let a = Dipole::new(s, i.coils.grid, &k, (&i.mask.0, i.mask.1), false)?;
    let w = weight(s, "medi", &i)?;
    let new = || s.vector(n);
    let mut w2 = new()?;
    s.copy(&w, &mut w2)?;
    s.project(Set::Demodulated, Some(&w), &mut w2)?;
    let mut edges = [new()?, new()?, new()?];
    let mut step = new()?;
    let mut product = new()?;
    let (mean, total) = (s.scalars(0.0)?, s.scalars(0.0)?);
    for (axis, edge) in edges.iter_mut().enumerate() {
        difference(s, d, (axis, false), false, (&w, 0), (&mut step, 0))?;
        // `M_e` is 1 where soft-thresholding `|grad W|` at edge times its mean leaves nothing.
        s.pixel(Pixel::Set(num(1.0)), &w, &mut product)?;
        s.project(Set::Modulus, Some(&product), &mut step)?;
        s.measure(Norm::One, plane, (0, 0), &step, &total)?;
        let scale = p.number("edge")? / n as f64;
        s.map(Op::Mul, num(scale), per(&total), &mean)?;
        s.soft(per(&mean), plane, (0, 0), &mut step)?;
        s.pixel(Pixel::Zero, &step, edge)?;
    }
    let lam = s.scalars(p.number("lam")?)?;
    rec.put(s, Stat::Lam, per(&lam))?;
    let mut system = System::<S> {
        dims: d,
        w,
        w2,
        edges,
        weight: [new()?, new()?, new()?],
        step,
        product,
        sum: new()?,
        image: new()?,
        back: new()?,
    };
    let mut phasor = new()?;
    s.pixel(Pixel::Phasor(1.0), &field, &mut phasor)?;
    let (mut chi, mut theta, mut mismatch) = (new()?, new()?, new()?);
    let (mut delta, mut rhs, mut residual) = (new()?, new()?, new()?);
    let eps = p.number("eps")?;
    let rule = Rule {
        max_iter: p.count("cg_iter")?,
        tol: 0.0,
        check_every: 1,
        early_exit: false,
    };
    let mut cg: Option<Cg<S>> = None;
    for _ in 0..p.count("outer")? {
        a.field_of(s, &chi, &mut theta)?;
        s.mismatch(&phasor, &theta, &mut mismatch)?;
        s.pixel(Pixel::Imag, &mismatch, &mut residual)?;
        times(s, &system.w2, &residual, &mut system.back)?;
        a.field_of(s, &system.back, &mut rhs)?;
        system.reweigh(s, &chi, eps)?;
        system.regulariser(s, neg(&lam), &chi, &mut rhs)?;
        s.project(Set::Real, None, &mut rhs)?;
        s.zero(&mut delta)?;
        let mut apply =
            |s: &S, v: &S::Vector, out: &mut S::Vector| system.normal(s, &a, &lam, v, out);
        let cg = match &mut cg {
            Some(c) => {
                c.restart(s, &mut apply, &rhs, (&delta, true))?;
                c
            }
            None => cg.insert(Cg::start(s, n, rule, &mut apply, &rhs, (&delta, true))?),
        };
        cg.unreported();
        cg.advance(s, rule.max_iter, &mut apply, &mut delta)?;
        s.axpby(num(1.0), &delta, num(1.0), &mut chi)?;
    }
    // `1/2 ||W (exp(i phi) - exp(i D chi))||^2 + lam sum |M_e grad chi|`.
    a.field_of(s, &chi, &mut theta)?;
    s.mismatch(&phasor, &theta, &mut mismatch)?;
    s.pixel(Pixel::Set(num(1.0)), &mismatch, &mut system.product)?;
    s.axpby(num(-1.0), &system.product, num(1.0), &mut mismatch)?;
    times(s, &system.w, &mismatch, &mut system.back)?;
    let fit = s.scalars(0.0)?;
    s.dot(&system.back, &system.back, &fit)?;
    s.map(Op::Mul, num(0.5), per(&fit), &fit)?;
    system.reweigh(s, &chi, 0.0)?;
    s.pixel(Pixel::Set(num(0.0)), &chi, &mut system.image)?;
    for axis in 0..3 {
        difference(s, d, (axis, false), false, (&chi, 0), (&mut system.step, 0))?;
        times(s, &system.edges[axis], &system.step, &mut system.product)?;
        let square = &mut system.product;
        s.project(Set::Demodulated, Some(&system.step), square)?;
        times(s, &system.edges[axis], square, &mut system.back)?;
        s.axpby(num(1.0), &system.back, num(1.0), &mut system.image)?;
    }
    // `sqrt(a) = a / sqrt(a)`, 0 where `a` is.
    s.copy(&system.image, &mut system.sum)?;
    s.project(Set::InverseRoot, None, &mut system.sum)?;
    times(s, &system.sum, &system.image, &mut system.product)?;
    let tv = s.scalars(0.0)?;
    s.measure(Norm::One, plane, (0, 0), &system.product, &tv)?;
    let value = rec.at(Stat::Objective);
    s.map(Op::Mul, per(&lam), per(&tv), value)?;
    s.map(Op::Add, per(value), per(&fit), value)?;
    // The mask carries sqrt(weights), so the output is cut by where `W` is 0.
    s.pixel(Pixel::Zero, &system.w, &mut system.product)?;
    s.pixel(Pixel::Set(num(1.0)), &chi, &mut system.sum)?;
    s.axpby(num(-1.0), &system.product, num(1.0), &mut system.sum)?;
    times(s, &system.sum, &chi, &mut out[0])?;
    rec.done(s)
}
