//! `cg_sense_b0`: `cg_sense` on [`SenseB0`], the off-resonance-corrected non-Cartesian SENSE.

use super::super::algo::cg::CG;
use super::super::meta::*;
use super::super::methods::cg_sense::{STOP, WEIGHT, cg_on};
use super::super::methods::{Array, Inputs, Named, Record};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::reg::l2;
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

const FIELD: ArraySpec = ArraySpec {
    name: "field_map",
    real: true,
    rank: 4,
    unit: "Hz",
    required: true,
    doc: "(..., H, W), the leading dims 1 or k-space's; phase grows as +2 pi f t.",
};

const TIMES: ArraySpec = ArraySpec {
    name: "sample_times",
    real: true,
    rank: 1,
    unit: "s",
    required: true,
    doc: "(M,) seconds after excitation of each sample.",
};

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
        let fits = matches!(s.array("field_map"), Some([i, f, h, w])
            if [1, g.items].contains(i) && [1, g.frames].contains(f) && (*h, *w) == (g.h, g.w));
        if !fits || s.array("sample_times").map(|t| t[0]) != s.samples() {
            return Err(Error::Value(format!(
                "cg_sense_b0: field_map must be (items, frames, {}, {}) and sample_times (M,), \
                 got {:?} and {:?}",
                g.h,
                g.w,
                s.array("field_map"),
                s.array("sample_times")
            )));
        }
        Ok(())
    },
};

fn real<'a, S: Ops>(arrays: &'a [Named<S>], name: &str) -> Result<(&'a S::Weights, &'a [usize])> {
    (arrays.iter())
        .find_map(|a| match &a.data {
            Array::Real(v) if a.name == name => Some((v, &a.dims[..])),
            _ => None,
        })
        .ok_or_else(|| Error::Value(format!("cg_sense_b0: requires the array {name}")))
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let (map, dims) = real(&i.arrays, "field_map")?;
    let field = Field {
        map,
        map_lead: super::super::space::Lead {
            items: dims[0],
            frames: dims[1],
        },
        times: real(&i.arrays, "sample_times")?.0,
        segments: p.count("segments")?,
    };
    let mut a = SenseB0::new(s, i.coils, i.maps, &off, &field, i.mask)?;
    cg_on(s, &mut a, (i.y, i.x_init, i.x_ref), p, &mut out[0], rec)
}
