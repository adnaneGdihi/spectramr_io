//! `cg_sense_b0`: `cg_sense` on [`SenseB0`], the off-resonance-corrected non-Cartesian SENSE.

use super::super::algo::cg::CG;
use super::super::check::Shape;
use super::super::meta::*;
use super::super::methods::cg_sense::{STOP, WEIGHT, cg_on};
use super::super::methods::{Inputs, Named, Record};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::reg::l2;
use super::super::space::Lead;
use super::sense_b0::{Field, SenseB0};
use super::{NUFFT, Ops, TRAJECTORY, held, off_grid, refuse_trajectory};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

pub(in crate::solvers) const SEGMENTS: &[ParamSpec] = &[ParamSpec {
    name: "segments",
    ty: Ty::Int,
    default: Default::Required,
    must: Must::AtLeast(2.0),
    doc: "Time segments L, one NUFFT each. 4 max|f| T + 2 over a readout of T seconds is safe.",
}];

pub(in crate::solvers) const FIELD: ArraySpec = ArraySpec::real(
    "field_map",
    2,
    "(H, W) per item or once for all; phase grows as +2 pi f t.",
)
.in_unit("Hz")
.per_item();

pub(in crate::solvers) const TIMES: ArraySpec = ArraySpec::real(
    "sample_times",
    1,
    "(M,) seconds after excitation of each sample.",
)
.in_unit("s");

pub static META: SolverMeta = SolverMeta {
    name: "cg_sense_b0",
    doc: "Off-resonance-corrected non-Cartesian SENSE, time-segmented: cg_sense_nufft with \
          A x(t) = sum_r S x exp(+i 2 pi f t) exp(-i k(t) r).",
    citation: "Sutton, Noll and Fessler, IEEE Trans Med Imaging 22:178 (2003)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_nufft_b0",
    regularisers: &[l2::PAIR],
    tier: 2,
    workflows: &[
        Workflow::Functional,
        Workflow::Structural,
        Workflow::Dynamic,
    ],
    map_sets: Axis::Independent,
    optional: &[Input::Weights, Input::ReferenceImage, Input::InitialImage],
    arrays: &[TRAJECTORY, FIELD, TIMES],
    linear: true,
    convergence: Convergence::LinearSystem,
    params: &[SEGMENTS, WEIGHT, STOP],
    refuse: |s, _| {
        refuse_trajectory("cg_sense_b0", s)?;
        refuse_field(&META, s)
    },
    ..NUFFT
};

/// The field map's and the sample times' shapes against the call's.
pub(in crate::solvers) fn refuse_field(m: &SolverMeta, s: &Shape) -> Result<()> {
    let g = s.coils.grid;
    let fits = matches!(s.array("field_map"), Some([_, h, w]) if (*h, *w) == (g.h, g.w));
    if !fits || s.array("sample_times").map(|t| t[0]) != s.samples(m) {
        return Err(Error::Value(format!(
            "{}: field_map must be ({}, {}) per item and sample_times (M,), got {:?} and {:?}",
            m.name,
            g.h,
            g.w,
            s.array("field_map"),
            s.array("sample_times")
        )));
    }
    Ok(())
}

/// The off-resonance inputs among a call's arrays.
pub(in crate::solvers) fn field_of<'a, S: Ops>(
    name: &str,
    arrays: &'a [Named<S>],
    p: &Params,
) -> Result<Field<'a, S>> {
    let (map, items, _) = held(name, arrays, "field_map")?;
    Ok(Field {
        map,
        map_lead: Lead { items, frames: 1 },
        times: held(name, arrays, "sample_times")?.0,
        segments: p.count("segments")?,
    })
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let field = field_of(META.name, &i.arrays, p)?;
    let mut a = SenseB0::new(s, i.coils, i.maps, &off, &field, i.mask, true)?;
    cg_on(s, &mut a, (i.y, i.x_init, i.x_ref), p, &mut out[0], rec)
}
