//! `kt_pca`: SENSE with a Gaussian prior in x-PC space, the principal components those of training
//! data and the variances the energies of their coefficients at every pixel. [`super::kt_blast`]
//! with the DFT along the frames replaced by a basis from the data.

use super::Ops;
use super::along::{Along, Components};
use super::kt_blast;
use super::trained::{STOP, WEIGHT, solve};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::kspace::calib::Ops as Calibrate;
use crate::solvers::lowrank::shared::frames;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::Pair;

const PRIOR: Pair = Pair {
    g: "weighted_squared_l2",
    transform: "temporal_pca",
    exact_prox: true,
    quadratic: true,
};
const COMPONENTS: &[ParamSpec] = &[ParamSpec {
    name: "components",
    ty: Ty::Maybe(&Ty::Int),
    default: Default::None,
    must: Must::AtLeast(1.0),
    doc: "The leading principal components of training - x_ref that the image may use, at most the \
          frames. None: all, each weighted by its own energy.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "kt_pca",
    doc: "k-t PCA: argmin 1/2 ||A x - y||^2 + mu/2 ||F (x - x_ref) / s||^2 over x - x_ref in the \
          span of the principal components of training - x_ref, F the coefficients of those \
          components and s = |F (training - x_ref)|.",
    citation: "Pedersen et al., Magn Reson Med 62:706 (2009)",
    regularisers: &[PRIOR],
    accel_limit: "none hard; the image has only the temporal behaviour the training data show",
    params: &[COMPONENTS, WEIGHT, STOP],
    refuse: |s, p| {
        frames("kt_pca", s)?;
        let e = s.coils.grid.frames;
        match p.maybe("components")? {
            Some(k) if k as usize > e => Err(Error::Value(format!(
                "kt_pca: components must be at most the {e} frames, got {k}"
            ))),
            _ => Ok(()),
        }
    },
    ..kt_blast::META
};

pub fn run<S: Ops + Calibrate>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let k = p.maybe("components")?.map_or(g.frames, |k| k as usize);
    let pca = |s: &S, x: &S::Vector| Ok(Along::Components(Components::of(s, x, g, k)?));
    solve("kt_pca", s, i, p, out, rec, pca)
}
