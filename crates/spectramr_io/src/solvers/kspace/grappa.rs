//! `grappa`: every unsampled k-space point from its sampled neighbours in all coils, one kernel per
//! local sampling geometry, fitted on the calibration block of the same data.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{num, per, status};
use super::KSPACE;
use super::calib::{Calib, Ops, Systems, upload};
use super::fitting::{Buffers, Source, geometries, sampled, watch};
use super::geometry::{Geometry, Pattern};
use super::grappa_checks::{CALIBRATION, equations, holes, irregular, refuse};
use super::noise::{G_FACTOR, REDUCTION, amplification, systems};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::dynamic;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::methods::{Inputs, Record, Stat};
use std::sync::Arc;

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
          the mask is a lattice alone. Returns coil k-space; sampled points are unchanged.",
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
    params: &[PARAMS],
    refuse,
};

/// Patterns with fewer points than this are applied in one batched pass instead of one dense
/// product each.
const DENSE: usize = 128;

/// What one mask's fit and apply need.
struct Fit {
    mask: usize,
    calib: Calib,
    geo: Arc<Geometry>,
    /// The patterns with sources, the dense ones first.
    order: Vec<usize>,
    sys: Systems,
}

impl Fit {
    fn of(mask: usize, calib: Calib, geo: Arc<Geometry>) -> Self {
        let size = |k: &usize| geo.patterns[*k].points.len();
        let used = |k: &usize| !geo.patterns[*k].taps.is_empty();
        let mut order: Vec<usize> = (0..geo.patterns.len()).filter(used).collect();
        order.sort_by_key(|k| size(k) < DENSE);
        let found: Vec<&Pattern> = order.iter().map(|&k| &geo.patterns[k]).collect();
        let sys = systems(&calib, &found);
        Fit {
            mask,
            calib,
            geo,
            order,
            sys,
        }
    }

    fn patterns(&self) -> impl Iterator<Item = &Pattern> {
        self.order.iter().map(|&k| &self.geo.patterns[k])
    }

    fn dense(&self) -> usize {
        self.patterns()
            .take_while(|p| p.points.len() >= DENSE)
            .count()
    }
}

/// The flat offsets of the window's taps from its centre, as two's complement.
pub(super) fn offsets((wh, ww): (usize, usize), w: usize) -> Vec<u32> {
    (0..wh * ww)
        .map(|t| {
            let at = (t / ww) as isize - (wh / 2) as isize;
            (at * w as isize + (t % ww) as isize - (ww / 2) as isize) as i32 as u32
        })
        .collect()
}

pub fn run<S: Ops + dynamic::Ops + Dense>(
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
    let y = i.y.kspace()?;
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
                s.share(v, &mut all)?;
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
    let state = s.scalars(status::CONVERGED)?;
    if !fits.is_empty() {
        // One set of buffers, sized for the largest mask.
        let calibs: Vec<Calib> = fits.iter().map(|f| f.calib).collect();
        let syses: Vec<Systems> = fits.iter().map(|f| f.sys.clone()).collect();
        let mut fit = Buffers::new(s, &calibs, &syses)?;
        let dense = |f: &Fit| {
            let sizes = f.patterns().take(f.dense());
            let each = sizes.map(|p| (p.taps.len() + 1) * f.calib.coils * p.points.len());
            each.max().unwrap_or(0)
        };
        let mut values = s.apply_scratch(fits.iter().map(dense).max().unwrap_or(0))?;
        for f in &fits {
            let range = if masks == 1 {
                0..items
            } else {
                f.mask..f.mask + 1
            };
            let ids = upload(s, &f.sys)?;
            let system = (&f.sys, &ids);
            fit.solve(s, &f.calib, system, range.clone(), &source, lam)?;
            watch(s, &fit.weights, &state)?;
            let tap = offsets(f.calib.window, plane.1);
            let (at, dense) = (s.indices(&tap)?, f.dense());
            let flat = |p: &Pattern| p.points.iter().map(|&q| q as u32).collect::<Vec<u32>>();
            for (k, pattern) in f.patterns().take(dense).enumerate() {
                let own: Vec<u32> = pattern.taps.iter().map(|&t| tap[t]).collect();
                let (own, points) = (s.indices(&own)?, s.indices(&flat(pattern))?);
                s.interpolate(
                    (c.coils, hw, c.coils),
                    (&own, pattern.taps.len()),
                    (&points, pattern.points.len()),
                    (&points, hw),
                    (&fit.weights, f.sys.start[k] as usize * f.sys.nt),
                    range.clone(),
                    y,
                    &mut values,
                    x,
                )?;
            }
            let (mut points, mut which) = (Vec::new(), Vec::new());
            for (k, pattern) in f.patterns().enumerate().skip(dense) {
                points.extend(flat(pattern));
                which.extend(std::iter::repeat_n(k as u32, pattern.points.len()));
            }
            if !points.is_empty() {
                let count = points.len();
                let (points, which) = (s.indices(&points)?, s.indices(&which)?);
                s.interpolate_points(
                    (c.coils, hw),
                    system,
                    &at,
                    (&points, &which, count),
                    range,
                    y,
                    &fit.weights,
                    x,
                )?;
            }
        }
    }
    let gain = amplification(s, c, &source, &geos, lam)?;
    rec.put(s, Stat::GFactorP95, per(&gain))?;
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
