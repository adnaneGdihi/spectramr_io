//! `muse`: multiplexed sensitivity encoding of interleaved multi-shot EPI with shot-to-shot phase
//! (Chen 2013).

use super::super::algo::cg::CG;
use super::super::meta::*;
use super::super::ops::shots::{Shot, Shots};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Lead, Op, num, per, status};
use super::super::splitting::{Set, copy_block};
use super::Stat;
use super::cg_sense::{STOP, WEIGHT, cg_on};
use super::{Given, Inputs, Record};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use std::f64::consts::PI;

const SHOTS: &[ParamSpec] = &[
    ParamSpec {
        name: "shots",
        ty: Ty::Int,
        default: Default::Required,
        must: Must::AtLeast(2.0),
        doc: "The number of shots, at most 16 and at most what the coils can unfold.",
    },
    ParamSpec {
        name: "width",
        ty: Ty::Number,
        default: Default::Number(0.16),
        must: Must::Above(0.0),
        doc: "The half-width of the Hann low pass of the shot images, as a fraction of each side.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "muse",
    doc: "Multi-shot reconstruction with shot phase: a CG-SENSE image per shot, its phase after a \
          Hann low pass, then one CG-SENSE of all shots with the maps S_c exp(i phi_s), which is \
          the joint fit of the C * shots virtual coils. status is the joint solve's, or where \
          that converged the first shot solve's that did not. shot holds the shot (0 based) of each row \
          of k-space; rows the mask leaves out are not read. shot_phase is in radians.",
    citation: "Chen et al., NeuroImage 72:41 (2013)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[super::super::reg::l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "shots at most the coils' unfolding of one shot",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[],
    arrays: &[ArraySpec::real(
        "shot",
        1,
        "The shot of each row, 0 to shots - 1.",
    )],
    outputs: &[
        IMAGE,
        OutputSpec {
            name: "shot_phase",
            real: true,
            unit: "rad",
            dims: &[Dim::Count("shots"), Dim::Plane],
        },
    ],
    quality: &[],
    linear: false,
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: false,
    params: &[SHOTS, WEIGHT, STOP],
    refuse: |s, p| {
        let (shots, rows) = (p.count("shots")?, s.coils.grid.h);
        let got = s.array("shot").map(|d| d[0]);
        if got != Some(rows) || shots > 16 || shots > rows || s.coils.grid.frames != 1 {
            return Err(Error::Value(format!(
                "muse: needs k-space (..., C, H, W), one shot index per row and shots <= 16; got \
                 H = {rows}, shot of length {got:?} and shots = {shots}"
            )));
        }
        Ok(())
    },
};

/// The Hann low pass `(1, h, w)` in centred k-space.
fn hann(h: usize, w: usize, width: f64) -> Vec<f32> {
    let axis = |n: usize| -> Vec<f64> {
        let half = (width * n as f64).round().max(1.0);
        (0..n)
            .map(|k| {
                let k = k as f64 - (n / 2) as f64;
                if k.abs() <= half {
                    0.5 + 0.5 * (PI * k / (half + 1.0)).cos()
                } else {
                    0.0
                }
            })
            .collect()
    };
    let (y, x) = (axis(h), axis(w));
    y.iter()
        .flat_map(|a| x.iter().map(move |b| (a * b) as f32))
        .collect()
}

/// `out = a`, or `b` where `a` is converged.
fn unless_converged<S: Backend>(
    s: &S,
    a: &S::Scalars,
    b: &S::Scalars,
    out: &S::Scalars,
) -> Result<()> {
    let (done, rest) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.map(Op::Sub, per(a), num(status::CONVERGED), &done)?;
    s.map(Op::IsZero, per(&done), num(0.0), &done)?;
    s.map(Op::IsZero, per(&done), num(0.0), &rest)?;
    s.map(Op::Gate, per(b), per(&done), &done)?;
    s.map(Op::Gate, per(a), per(&rest), &rest)?;
    s.map(Op::Add, per(&done), per(&rest), out)
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (h, w, count) = (g.h, g.w, p.count("shots")?);
    let shot = i
        .real("shot")
        .ok_or_else(|| Error::Value("muse: requires the array shot".into()))?;
    let rows = s.host(shot.0)?;
    if let Some(rows) = &rows {
        let bad = rows
            .iter()
            .any(|&v| v.fract() != 0.0 || !(0.0..count as f64).contains(&v));
        if bad || (0..count).any(|n| !rows.contains(&(n as f64))) {
            return Err(Error::Value(format!(
                "muse: shot must hold integers 0 to {} and each at least once",
                count - 1
            )));
        }
    }
    let (maps, mask) = (
        i.maps
            .ok_or_else(|| Error::Value("muse: needs maps".into()))?,
        i.mask,
    );
    let lead = mask.1;
    let pixels = h * w;
    let y = i.y.kspace()?;
    let low = s.weights(&hann(h, w, p.number("width")?))?;
    let low = s.dft_order((&low, Lead::ONE), (h, w), false)?;
    let single = Coils {
        grid: g,
        sets: 1,
        coils: 1,
        maps: Lead::ONE,
    };
    let mut shots = Vec::with_capacity(count);
    for n in 0..count {
        let sampled: Vec<f32> = (i.geometry.iter().enumerate())
            .map(|(k, &m)| {
                let row = k / w % h;
                let mine = rows.as_ref().is_some_and(|r| r[row] == n as f64);
                if mine { m } else { 0.0 }
            })
            .collect();
        let mask = s.weights(&sampled)?;
        shots.push(Shot {
            power: s.dft_order((&mask, lead), (h, w), true)?,
            mask,
            phasor: None,
        });
    }
    let mut a = Shots::new(s, i.coils, maps, (lead, shots))?;
    // The status of the first shot solve that did not converge.
    let held = s.scalars(status::CONVERGED)?;
    for n in 0..count {
        a.alone = Some(n);
        let mut x = s.vector(pixels)?;
        cg_on(s, &mut a, (Given::Kspace(y), None, None), p, &mut x, rec)?;
        unless_converged(s, &held, rec.at(Stat::Status), &held)?;
        s.filter(&single, (&low, Lead::ONE), &mut x)?;
        s.project(Set::Phasor, None, &mut x)?;
        a.shots[n].phasor = Some(x);
    }
    a.alone = None;
    cg_on(
        s,
        &mut a,
        (Given::Kspace(y), None, None),
        p,
        &mut out[0],
        rec,
    )?;
    let joint = rec.at(Stat::Status);
    unless_converged(s, joint, &held, joint)?;
    for (n, shot) in a.shots.iter().enumerate() {
        if let Some(phasor) = &shot.phasor {
            copy_block(s, (h, w), pixels, (phasor, 0), (&mut out[1], n))?;
        }
    }
    s.project(Set::Angle, None, &mut out[1])
}
