//! `grappa`: every unsampled k-space point from its sampled neighbours in all coils, one kernel per
//! local sampling geometry, fitted on the calibration block of the same data.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{num, per, status};
use super::KSPACE;
use super::calib::{Calib, Systems};
use super::fitting::{Buffers, Source, geometries, sampled, watch};
use super::geometry::Geometry;
use super::grappa_apply::Fit;
use super::grappa_checks::{CALIBRATION, equations, holes, irregular, refuse};
use super::grappa_options::{HighPass, OPTIONS, polynomial, varied};
use super::noise::{G_FACTOR, REDUCTION, amplification};
use super::{grappa_poly, grappa_refit};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::{dynamic, fit};

const fn window(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(1.0),
        doc,
    }
}

pub(super) const PARAMS: &[ParamSpec] = &[
    window(
        "window_h",
        "Odd kernel height in grid samples. None: 2 R + 1 along an axis sampled every R-th line, \
         else 5.",
    ),
    window("window_w", "Odd kernel width in grid samples; as window_h."),
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(0.0),
        doc: "The ridge of each kernel fit, lam ||A^H A||_F / unknowns.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "grappa",
    doc: "Calibrated k-space interpolation: each unsampled sample is a linear combination of the \
          sampled samples of every coil in its window, with weights fitted by ridge regression on \
          the fully sampled centre block. With the array calibration they are fitted on that and \
          the mask is a lattice alone. Options: a high-pass filter around the fit, repeated \
          fits on the filled k-space, a second-order polynomial kernel. Returns coil k-space; sampled points are unchanged.",
    citation: "Griswold et al., Magn Reson Med 47:1202 (2002)",
    family: Family::KspaceInterp,
    algorithm: Algorithm::ADJOINT,
    operator: "grappa_interpolation",
    regularisers: &[],
    tier: 1,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::LatticeWithCalibration,
    accel_limit: "none hard; noise amplification grows with the acceleration over the coil count",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[CALIBRATION],
    outputs: &[KSPACE],
    quality: &[
        REDUCTION,
        QualityReq::new(
            "calibration_equations_per_unknown",
            Limit::AtLeast(2.0),
            equations,
        ),
        QualityReq::new("holes_without_sources", Limit::AtMost(0.0), holes),
        QualityReq::new("off_lattice", Limit::AtMost(0.0), irregular),
        G_FACTOR,
    ],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS, OPTIONS],
    refuse,
};

/// The flat offsets of the window's taps from its centre, as two's complement.
pub(super) fn offsets((wh, ww): (usize, usize), w: usize) -> Vec<u32> {
    (0..wh * ww)
        .map(|t| {
            let at = (t / ww) as isize - (wh / 2) as isize;
            (at * w as isize + (t % ww) as isize - (ww / 2) as isize) as i32 as u32
        })
        .collect()
}

pub fn run<S: super::Ops + dynamic::Ops + Dense + fit::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let Some(c) = p.maybe("high_pass")? else {
        return fill(s, &i, i.y.kspace()?, p, x, rec);
    };
    let filter = HighPass::new(s, &i, c, p.number("high_pass_width")?)?;
    let y = filter.data(s, &i)?;
    fill(s, &i, &y, p, x, rec)?;
    filter.undo(s, &i, x)
}

/// The kernels fitted on `y`, and its unsampled points filled with them.
fn fill<S: super::Ops + dynamic::Ops + Dense + fit::Ops>(
    s: &S,
    i: &Inputs<S>,
    y: &S::Vector,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
) -> Result<()> {
    let c = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let (hw, items) = (c.grid.plane(), c.grid.items);
    let lam = p.number("lam")?;
    // Sampled points are copied through, everything else starts at 0.
    s.copy(y, x)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), x)?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let mut repeated = None;
    let source = match i.complex_lead(CALIBRATION.name) {
        Some((v, &[_, h, w], lead)) => {
            let shared = lead == 1 && items > 1;
            if shared {
                let mut all = s.vector(c.coils * h * w)?;
                dynamic::Ops::share(s, v, &mut all)?;
                repeated = Some(all);
            }
            Source {
                data: repeated.as_ref().unwrap_or(v),
                apart: Some((h, w)),
                shared,
            }
        }
        _ => Source::own(y),
    };
    let geos = geometries(("grappa", source.apart), i.geometry, masks, plane, p)?;
    if let Some((v, &[_, h, w], _)) = i.complex_lead(CALIBRATION.name) {
        let widest = |of: fn(&Geometry) -> usize| geos.iter().map(|g| of(g)).max().unwrap_or(1);
        let window = (widest(|g| g.window.0), widest(|g| g.window.1));
        sampled(s, "grappa", v, (c.coils, h, w), window)?;
    }
    let state = s.scalars(status::CONVERGED)?;
    if polynomial(p)? {
        grappa_poly::run(s, i, (&geos, lam), x, &state)?;
        rec.put(s, Stat::Status, per(&state))?;
        return rec.put(s, Stat::Iterations, num(0.0));
    }
    let fits: Vec<Fit> = (geos.iter().enumerate())
        .map(|(m, g)| Fit::of(m, source.calib(c.coils, plane, g), g.clone()))
        .filter(|f| f.sys.count() > 0)
        .collect();
    for f in &fits {
        if lam == 0.0 && f.calib.equations() < f.sys.largest() {
            return Err(Error::Value(format!(
                "grappa: {} calibration windows for {} unknowns need lam > 0",
                f.calib.equations(),
                f.sys.largest()
            )));
        }
    }
    rec.put(s, Stat::Iterations, num(0.0))?;
    if !fits.is_empty() {
        // One set of buffers, sized for the largest mask.
        let calibs: Vec<Calib> = fits.iter().map(|f| f.calib).collect();
        let syses: Vec<Systems> = fits.iter().map(|f| f.sys.clone()).collect();
        let mut fit = Buffers::new(s, &calibs, &syses)?;
        let mut values = s.apply_scratch(fits.iter().map(Fit::values).max().unwrap_or(0))?;
        let mut ready = Vec::with_capacity(fits.len());
        for f in fits {
            let range = if masks == 1 {
                0..items
            } else {
                f.mask..f.mask + 1
            };
            let up = f.upload(s, plane.1)?;
            fit.solve(s, &f.calib, (&f.sys, &up.ids), range.clone(), &source, lam)?;
            watch(s, &fit.weights, &state)?;
            let from = (y, &fit.weights);
            f.apply(s, &up, range.clone(), from, &mut values, (hw, x))?;
            ready.push((f, up, range));
        }
        if p.count("refits")? > 0 {
            let job = grappa_refit::Job {
                coils: c,
                fits: &ready,
                masks: i.geometry,
                y,
                lam,
            };
            grappa_refit::run(s, &job, p, (&mut fit, &mut values), x, (&state, rec))?;
        }
    }
    if !varied(p)? {
        let gain = amplification(s, c, &source, &geos, lam)?;
        rec.put(s, Stat::GFactorP95, per(&gain))?;
    }
    rec.put(s, Stat::Status, per(&state))
}
