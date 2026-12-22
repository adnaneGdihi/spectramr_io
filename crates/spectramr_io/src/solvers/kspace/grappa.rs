//! `grappa`: every unsampled k-space point from its sampled neighbours in all coils, one kernel per
//! local sampling geometry, fitted on the calibration block of the same data.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Norm, Op, num, per, status};
use super::KSPACE;
use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::{Block, Pattern, auto_window, calibration_block, patterns};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};

const fn window(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(1.0),
        doc,
    }
}

const PARAMS: &[ParamSpec] = &[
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

fn refuse(_: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    for name in ["window_h", "window_w"] {
        if p.maybe(name)?
            .is_some_and(|v| (v as usize).is_multiple_of(2))
        {
            return Err(Error::Value(format!("grappa: {name} must be odd")));
        }
    }
    Ok(())
}

/// The window, block and patterns of one `(h, w)` mask.
fn geometry(
    mask: &[f32],
    plane: (usize, usize),
    params: &Params,
) -> Result<((usize, usize), Block, Vec<Pattern>)> {
    let block = calibration_block(mask, plane);
    let auto = auto_window(mask, plane, block);
    let given = |k, or| Ok::<_, Error>(params.maybe(k)?.map_or(or, |v| v as usize));
    let window = (given("window_h", auto.0)?, given("window_w", auto.1)?);
    Ok((window, block, patterns(mask, plane, window)))
}

/// Calibration windows over the unknowns of the largest kernel.
fn equations(l: &Look) -> f64 {
    let Ok((window, block, found)) = geometry(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    let taps = found.iter().map(|p| p.taps.len()).max().unwrap_or(0);
    match taps * l.coils {
        0 => f64::INFINITY,
        n => block.windows(window) as f64 / n as f64,
    }
}

/// Unsampled points whose window holds no sample: they could only stay zero, so the call is refused.
fn holes(l: &Look) -> f64 {
    let Ok((_, _, found)) = geometry(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    (found.iter().filter(|p| p.taps.is_empty()))
        .map(|p| p.points.len() as f64)
        .sum()
}

pub static META: SolverMeta = SolverMeta {
    name: "grappa",
    doc: "Calibrated k-space interpolation: each unsampled sample is a linear combination of the \
          sampled samples of every coil in its window, with weights fitted by ridge regression on \
          the fully sampled centre block. Returns coil k-space; sampled points are unchanged.",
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
    sampling: Sampling::WithCalibration,
    accel_limit: "none hard; noise amplification grows with the acceleration over the coil count",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: &[
        QualityReq {
            name: "calibration_equations_per_unknown",
            limit: Limit::AtLeast(2.0),
            on_fail: OnFail::Warn,
            measure: equations,
        },
        QualityReq {
            name: "holes_without_sources",
            limit: Limit::AtMost(0.0),
            on_fail: OnFail::Raise,
            measure: holes,
        },
    ],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

/// One mask's kernels: the systems of its non-empty patterns.
fn systems(c: &Calib, found: &[Pattern]) -> Systems {
    let mut sys = Systems::new(c.coils);
    for p in found.iter().filter(|p| !p.taps.is_empty()) {
        let sources = (p.taps.iter()).flat_map(|&t| (0..c.coils).map(move |k| c.column(t, k)));
        sys.push(sources, (0..c.coils).map(|k| c.column(c.centre(), k)));
    }
    sys
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let c = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let (hw, items) = (c.grid.plane(), c.grid.items);
    let lam = p.number("lam")?;
    // Sampled points are copied through, everything else starts at 0.
    s.copy(i.y, x)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), x)?;
    let state = s.scalars(status::CONVERGED)?;
    let masks = i.mask.1.items * i.mask.1.frames;
    for (m, mask) in i.geometry.chunks(hw).take(masks).enumerate() {
        let range = if masks == 1 { 0..items } else { m..m + 1 };
        let (window, block, found) = geometry(mask, plane, p)?;
        let calib = Calib {
            coils: c.coils,
            plane,
            window,
            block,
        };
        if block.height < window.0 || block.width < window.1 {
            return Err(Error::Value(format!(
                "grappa: the fully sampled centre block is {} x {}, smaller than the window \
                 {} x {}",
                block.height, block.width, window.0, window.1
            )));
        }
        let sys = systems(&calib, &found);
        if lam == 0.0 && calib.equations() < sys.largest() {
            return Err(Error::Value(format!(
                "grappa: {} calibration windows for {} unknowns need lam > 0",
                calib.equations(),
                sys.largest()
            )));
        }
        if sys.count() == 0 {
            continue;
        }
        let u = calib.unknowns();
        let ids = upload(s, &sys)?;
        let mut gram = s.wide(u * u)?;
        let mut scratch = s.solve_scratch(&sys)?;
        let mut windows = s.gram_scratch(&calib)?;
        let mut weights = s.vector(sys.weights())?;
        s.calib_gram(&calib, range.clone(), i.y, &mut windows, &mut gram)?;
        let system = (&sys, &ids);
        s.ridge_solve(
            system,
            (u, lam),
            range.clone(),
            &gram,
            &mut scratch,
            &mut weights,
        )?;
        let peak = s.scalars(0.0)?;
        s.measure(Norm::Peak, (1, sys.weights()), (0, 0), &weights, &peak)?;
        let found_status = s.scalars(0.0)?;
        s.map(Op::Within, per(&peak), num(f64::MAX), &found_status)?;
        s.map(Op::Max, per(&state), per(&found_status), &state)?;
        // One buffer for the source values and results of the largest pattern.
        let used = || found.iter().filter(|p| !p.taps.is_empty());
        let largest = used().map(|p| (p.taps.len() + 1) * c.coils * p.points.len());
        let mut values = s.apply_scratch(largest.max().unwrap_or(0))?;
        for (k, pattern) in used().enumerate() {
            let offsets: Vec<u32> = (pattern.taps.iter())
                .map(|&t| {
                    let (dh, dw) = (t / window.1, t % window.1);
                    let at = (dh as isize - (window.0 / 2) as isize) * plane.1 as isize
                        + dw as isize
                        - (window.1 / 2) as isize;
                    at as i32 as u32
                })
                .collect();
            let points: Vec<u32> = pattern.points.iter().map(|&q| q as u32).collect();
            let (offsets, points) = (s.indices(&offsets)?, s.indices(&points)?);
            s.interpolate(
                (c.coils, hw),
                (&offsets, pattern.taps.len()),
                (&points, pattern.points.len()),
                (&weights, sys.start[k] as usize * sys.nt),
                range.clone(),
                i.y,
                &mut values,
                x,
            )?;
        }
    }
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
