//! `sms_sense`: SENSE of one collapsed simultaneous multi-slice plane. `A x = M sum_s P_s F S_s x_s`
//! with `P_s` the CAIPI phase of slice `s` (`super::sms`), solved by CG.

use super::super::algo::cg::CG;
use super::super::check::Shape;
use super::super::lowrank;
use super::super::meta::*;
use super::super::ops::sense::Sense;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::reg::l2;
use super::sms::{Ops, Sms};
use super::sms_op::{SmsSense, bound};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::cg_sense::{STOP, WEIGHT, cg_on};
use crate::solvers::methods::{Array, Inputs, Record};

/// The shifts in whole samples of an axis of `n`, when each is one to the precision of a float32.
fn whole(shifts: &[f32], n: usize) -> Option<Vec<u32>> {
    let own = |&d: &f32| {
        let (d, size) = (f64::from(d), n as f64);
        let k = (d * size).round();
        let near = (d - k / size).abs() <= f64::from(f32::EPSILON) * d.abs().max(1.0);
        near.then(|| k.rem_euclid(size) as u32)
    };
    shifts.iter().map(own).collect()
}

const PARAMS: &[ParamSpec] = &[ParamSpec {
    name: "pe_axis",
    ty: Ty::Text,
    default: Default::Text("w"),
    must: Must::OneOf(&["w", "h"]),
    doc: "The plane axis the CAIPI shifts are along.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "sms_sense",
    doc: "SENSE of a simultaneous multi-slice plane: argmin 1/2 ||M sum_s P_s F S_s x_s - y||^2 + \
          mu/2 ||x - x_ref||^2 by CG, P_s the CAIPI phase of slice s. Returns the slices at their \
          own positions. maps (S, C, H, W) with map_sets=True. No g-factor is reported.",
    citation: "Setsompop et al., Magn Reson Med 67:1210 (2012)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sms_sense",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard; slices times the in-plane factor under the coil count to unfold",
    workflows: &[
        Workflow::Functional,
        Workflow::DiffusionWeighted,
        Workflow::Quantitative,
    ],
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage, Input::InitialImage],
    arrays: &[ArraySpec::real(
        "shifts",
        1,
        "(S,): each slice's CAIPI shift as a fraction of the field of view, towards increasing \
         index",
    )
    .on_host()],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[PARAMS, WEIGHT, STOP],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let slices = s.coils.sets;
    match s.array("shifts") {
        Some(&[n]) if s.maps && n == slices => Ok(()),
        got => Err(Error::Value(format!(
            "sms_sense: needs maps (S, C, H, W) with map_sets=True and shifts (S,); got {slices} \
             map sets and shifts {got:?}"
        ))),
    }
}

pub fn run<S: Ops + lowrank::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let missing = |what: &str| Error::Value(format!("sms_sense: requires {what}"));
    let Inputs {
        coils: c,
        y,
        maps,
        mask,
        x_init,
        x_ref,
        arrays,
        ..
    } = i;
    let Some(Array::Real(shifts)) = arrays.first().map(|a| &a.data) else {
        return Err(missing("the array shifts"));
    };
    let values = super::sms::shifts("sms_sense", p, c.sets)?;
    let maps = maps.ok_or_else(|| missing("maps"))?;
    let along_w = p.text("pe_axis")? == "w";
    let m = Sms {
        slices: c.sets,
        coils: c.coils,
        along_w,
    };
    let top = bound(s, c, &maps, (&mask.0, mask.1))?;
    let plane = (c.grid.h, c.grid.w);
    let n = if along_w { plane.1 } else { plane.0 };
    let Some(by) = whole(values, n) else {
        let mut a = SmsSense::new(s, (c, m), maps, (shifts, values), mask, top)?;
        return cg_on(s, &mut a, (y, x_init, x_ref), p, &mut out[0], rec);
    };
    // P F of a slice is F of the slice moved by whole samples: the moved slices are the images of
    // one SENSE problem, their maps its map sets, which takes one transform for each coil.
    let back: Vec<u32> = by.iter().map(|d| (n as u32 - d) % n as u32).collect();
    let (by, back) = (s.indices(&by)?, s.indices(&back)?);
    let image = Sms { coils: 1, ..m };
    let moved = |m: Sms, x: &S::Vector| {
        let mut to = s.like(x)?;
        s.roll_slices(&by, m, plane, x, &mut to)?;
        Ok::<_, Error>(to)
    };
    let mut a = Sense::new(s, c, Some(moved(m, &maps)?), mask)?.bounded(top);
    let x_init = x_init.map(|x| moved(image, x)).transpose()?;
    let x_ref = x_ref.map(|x| moved(image, x)).transpose()?;
    let mut x = s.vector(c.image())?;
    let data = (y, x_init.as_ref(), x_ref.as_ref());
    cg_on(s, &mut a, data, p, &mut x, rec)?;
    s.roll_slices(&back, image, plane, &x, &mut out[0])
}
