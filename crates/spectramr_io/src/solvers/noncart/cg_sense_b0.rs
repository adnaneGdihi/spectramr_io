//! `cg_sense_b0`: `cg_sense` on [`SenseB0`], the off-resonance-corrected non-Cartesian SENSE.

use super::super::algo::cg::CG;
use super::super::meta::*;
use super::super::methods::cg_sense::{STOP, WEIGHT, cg_on};
use super::super::methods::{Array, Inputs, Record};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::reg::l2;
use super::super::space::Lead;
use super::sense_b0::{Field, SenseB0};
use super::{Ops, TRAJECTORY, off_grid, refuse_trajectory};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

const SEGMENTS: &[ParamSpec] = &[ParamSpec {
    name: "segments",
    ty: Ty::Int,
    default: Default::Required,
    must: Must::AtLeast(2.0),
    doc: "Time segments L, one NUFFT each. 4 max|f| T + 2 over a readout of T seconds is safe.",
}];

const FIELD: ArraySpec = ArraySpec::real(
    "field_map",
    2,
    "(H, W) per item or once for all; phase grows as +2 pi f t.",
)
.in_unit("Hz")
.per_item();

const TIMES: ArraySpec = ArraySpec::real(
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
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::NonCartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: &[
        Workflow::Functional,
        Workflow::Structural,
        Workflow::Dynamic,
    ],
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage, Input::InitialImage],
    arrays: &[TRAJECTORY, FIELD, TIMES],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[SEGMENTS, WEIGHT, STOP],
    refuse: |s, _| {
        refuse_trajectory("cg_sense_b0", s)?;
        let g = s.coils.grid;
        let fits = matches!(s.array("field_map"), Some([_, h, w]) if (*h, *w) == (g.h, g.w));
        if !fits || s.array("sample_times").map(|t| t[0]) != s.samples() {
            return Err(Error::Value(format!(
                "cg_sense_b0: field_map must be ({}, {}) per item and sample_times (M,), got {:?} \
                 and {:?}",
                g.h,
                g.w,
                s.array("field_map"),
                s.array("sample_times")
            )));
        }
        Ok(())
    },
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let held = |name| {
        (i.arrays.iter())
            .find(|a| a.name == name)
            .and_then(|a| match &a.data {
                Array::Real(v) => Some((v, a.items)),
                Array::Complex(_) => None,
            })
            .ok_or_else(|| Error::Value(format!("cg_sense_b0: requires the array {name}")))
    };
    let (map, items) = held("field_map")?;
    let field = Field {
        map,
        map_lead: Lead { items, frames: 1 },
        times: held("sample_times")?.0,
        segments: p.count("segments")?,
    };
    let mut a = SenseB0::new(s, i.coils, i.maps, &off, &field, i.mask)?;
    cg_on(s, &mut a, (i.y, i.x_init, i.x_ref), p, &mut out[0], rec)
}
