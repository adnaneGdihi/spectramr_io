//! `subspace_cg`: conjugate gradients for the coefficient images `c` of `x = Phi c`, `Phi` a
//! caller's temporal basis `(E, K)`.

use super::Ops;
use super::shared::{FRAME, MULTI_FRAME};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::fit::MAX_T;
use crate::solvers::meta::*;
use crate::solvers::methods::{Array, Inputs, Record, Stat, absolute};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::reg::{Prox, l2, l2::L2};
use crate::solvers::space::{Op, per};

const STOP: &[ParamSpec] = &stop(100, 1e-6, 1e-7);
const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Number(0.0),
        must: Must::AtLeast(0.0),
        doc: "The weight of mu/2 ||c||^2, relative to the bound of ||A Phi||^2.",
    },
    SCALE,
];

const BASIS: ArraySpec = ArraySpec::complex(
    "basis",
    2,
    "The temporal basis (E, K), one column per component, K <= E, with orthonormal columns: \
     ||Phi^H Phi - I|| <= 1e-4.",
)
.shaped(&[Extent::Coupled, Extent::Any]);

pub static META: SolverMeta = SolverMeta {
    name: "subspace_cg",
    doc: "Subspace-constrained SENSE: argmin 1/2 ||A Phi c - y||^2 + mu/2 ||c||^2, image = Phi c.",
    citation: "Liang, ISBI (2007); Tamir et al., Magn Reson Med 77:180 (2017)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights],
    arrays: &[BASIS],
    outputs: &[IMAGE, COEFFICIENTS],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: |s, _| {
        // No Gram of the frames is decomposed here, so a fingerprint's whole axis may be coupled.
        let e = s.coils.grid.frames;
        if !(2..=MAX_T).contains(&e) {
            return Err(Error::Value(format!(
                "subspace_cg: couples 2 to {MAX_T} frames (the last leading dim of kspace), got {e}"
            )));
        }
        match s.array("basis") {
            Some(&[_, k]) if k <= e => Ok(()),
            got => Err(Error::Value(format!(
                "subspace_cg: basis must be ({e}, K) with K <= {e}, got {got:?}"
            ))),
        }
    },
};

/// The largest `||Phi^H Phi - I||` of a basis.
const ORTHONORMAL: f64 = 1e-4;

const COEFFICIENTS: OutputSpec = OutputSpec {
    name: "coefficients",
    real: false,
    unit: "as_input",
    dims: &[Dim::Of("basis", 1), Dim::Plane],
};

/// `A Phi`.
struct Subspace<'a, S: Ops> {
    a: Sense<S>,
    /// `Phi`, `(E, K)`.
    phi: &'a S::Vector,
    e: usize,
    k: usize,
    plane: (usize, usize),
    x: S::Vector,
    g: S::Vector,
}

impl<S: Ops> Subspace<'_, S> {
    fn expand(&mut self, s: &S, c: &S::Vector) -> Result<()> {
        let shape = (self.e, self.k);
        s.mix_basis(self.phi, shape, false, self.plane, c, &mut self.x)
    }

    fn project(&self, s: &S, c: &mut S::Vector) -> Result<()> {
        let shape = (self.k, self.e);
        s.mix_basis(self.phi, shape, true, self.plane, &self.g, c)
    }
}

impl<S: Ops> Operator<S> for Subspace<'_, S> {
    fn image_len(&self) -> usize {
        self.k * self.plane.0 * self.plane.1
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn forward(&mut self, s: &S, c: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.expand(s, c)?;
        self.a.forward(s, &self.x, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, c: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, &mut self.g)?;
        self.project(s, c)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, c: &mut S::Vector) -> Result<()> {
        self.a.rhs(s, y, &mut self.g)?;
        self.project(s, c)
    }

    fn normal(&mut self, s: &S, c: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.expand(s, c)?;
        self.a.normal(s, &self.x, &mut self.g)?;
        self.project(s, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        c: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match c {
            Some(c) => {
                self.expand(s, c)?;
                self.a.misfit(s, Some(&self.x), y, out)
            }
            None => self.a.misfit(s, None, y, out),
        }
    }

    /// Unknown in closed form for a basis that need not be orthonormal.
    fn bound(&mut self, _: &S, _: &S::Scalars) -> Result<bool> {
        Ok(false)
    }
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let Inputs {
        coils,
        y,
        maps,
        mask,
        arrays,
        ..
    } = i;
    let y = y.kspace()?;
    let found = arrays.iter().find_map(|a| match &a.data {
        Array::Complex(v) if a.name == BASIS.name => Some((v, &a.dims[..])),
        _ => None,
    });
    let Some((basis, &[e, k])) = found else {
        return Err(Error::Value("subspace_cg: requires the array basis".into()));
    };
    let off = s.scalars(0.0)?;
    s.departure(basis, (e, k), &off)?;
    if let Some(v) = s
        .read(&off)?
        .map(|v| v[0])
        .filter(|v| *v > ORTHONORMAL || v.is_nan())
    {
        return Err(Error::Value(format!(
            "subspace_cg: the basis needs orthonormal columns, ||Phi^H Phi - I|| <= \
             {ORTHONORMAL:e}, got {v:.3e}"
        )));
    }
    let mut a = Subspace {
        a: Sense::new(s, coils, maps, mask)?,
        phi: basis,
        e,
        k,
        plane: (g.h, g.w),
        x: s.vector(g.n())?,
        g: s.vector(g.n())?,
    };
    let n = a.image_len();
    let mut b = s.vector(n)?;
    a.rhs(s, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let mu = s.scalars(0.0)?;
    absolute(s, p.number("mu")?, p, rec.at(Stat::Lipschitz), &mu)?;
    rec.put(s, Stat::Lam, per(&mu))?;
    let (image, coefficients) = out.split_at_mut(1);
    let c = &mut coefficients[0];
    s.zero(c)?;
    let mut l2 = L2::new(s, mu)?;
    let shifted = p.number("mu")? > 0.0;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.normal(s, v, out)?;
        if shifted {
            l2.add_gradient(s, v, out)?;
        }
        Ok(())
    };
    let rule = p.rule(S::HOST)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&*c, true))?;
    cg.advance(s, rule.max_iter, &mut apply, c)?;
    rec.gate(s, &cg.gate)?;
    rec.objective(s, &mut a, (c, y), None)?;
    let (j, extra) = (rec.at(Stat::Objective), s.scalars(0.0)?);
    l2.value(s, c, &extra)?;
    s.map(Op::Add, per(j), per(&extra), j)?;
    s.mix_basis(basis, (e, k), false, (g.h, g.w), c, &mut image[0])
}
