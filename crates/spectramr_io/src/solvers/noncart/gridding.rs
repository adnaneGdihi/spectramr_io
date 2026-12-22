//! `gridding`: `x = S^H N^H (w y) / sum w`, `w` the density compensation. Dividing by `sum w`
//! gives `N^H W N` a unit diagonal, so the image is in the units of the object.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::ops::Operator;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Op, num, per, status};
use super::sense_nufft::{SenseNufft, sample_coils};
use super::{Ops, TRAJECTORY, off_grid, refuse_trajectory};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

const DENSITY: &[ParamSpec] = &[
    ParamSpec {
        name: "density",
        ty: Ty::Text,
        default: Default::Text("pipe"),
        must: Must::OneOf(&["pipe", "given"]),
        doc: "pipe computes the Pipe-Menon weights of the trajectory, given takes weights=.",
    },
    ParamSpec {
        name: "dcf_iterations",
        ty: Ty::Int,
        default: Default::Int(10),
        must: Must::AtLeast(1.0),
        doc: "Pipe-Menon iterations; unread with density=given.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "gridding",
    doc: "Density-compensated adjoint NUFFT, coils combined by their conjugate maps: \
          x = S^H N^H (w y) / sum w.",
    citation: "Pipe and Menon, Magn Reson Med 41:179 (1999)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "sense_nufft",
    regularisers: &[],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::NonCartesian,
    sampling: Sampling::Any,
    accel_limit: "none; undersampling shows as streaks or spiral swirl",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Maps],
    optional: &[Input::Weights],
    arrays: &[TRAJECTORY],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[DENSITY],
    refuse: |s, p| {
        refuse_trajectory("gridding", s)?;
        let given = s.inputs.contains(&Input::Weights);
        if given != (p.text("density")? == "given") {
            return Err(Error::Value(format!(
                "gridding: density={:?} and weights {} contradict each other",
                p.text("density")?,
                if given { "given" } else { "not given" }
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
    let (root, lead) = match p.text("density")? {
        "given" => i.mask,
        _ => {
            let spec = off.spec(&i.coils, (&i.mask.0, i.mask.1), false)?;
            (s.density(&spec, p.count("dcf_iterations")?)?, off.lead())
        }
    };
    // sum w per item: the squared norm of the weighted ones.
    let one = sample_coils(
        &super::super::space::Coils {
            coils: 1,
            ..i.coils
        },
        off.m(),
    );
    let mut v = s.vector(one.data())?;
    s.ones(&mut v)?;
    s.weigh(&one, (&root, lead), &mut v)?;
    let scale = s.scalars(0.0)?;
    s.dot(&v, &v, &scale)?;
    s.map(Op::Div, num(1.0), per(&scale), &scale)?;
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, (root, lead), false)?;
    let x = &mut out[0];
    a.rhs(s, i.y.kspace()?, x)?;
    s.scale(per(&scale), x)?;
    // Weights that are all zero leave nothing to divide by: breakdown.
    let dead = s.scalars(0.0)?;
    s.map(Op::IsZero, per(&scale), num(0.0), &dead)?;
    let st = rec.at(Stat::Status);
    s.map(Op::Add, per(&dead), num(status::CONVERGED), st)?;
    rec.put(s, Stat::Iterations, num(0.0))
}
