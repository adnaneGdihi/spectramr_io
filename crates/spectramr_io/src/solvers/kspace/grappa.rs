//! `grappa`: every unsampled k-space point from its sampled neighbours in all coils, one kernel per
//! local sampling geometry, fitted on the calibration block of the same data.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Norm, Op, num, per, status};
use super::KSPACE;
use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::{Geometry, Pattern, centre, geometry, off_lattice};
use super::noise::{G_FACTOR, REDUCTION, amplification, systems};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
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

pub(super) fn refuse(_: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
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
pub(super) fn geometry_of(
    mask: &[f32],
    plane: (usize, usize),
    params: &Params,
) -> Result<Arc<Geometry>> {
    let given = |k| Ok::<_, Error>(params.maybe(k)?.map(|v| v as usize));
    Ok(geometry(
        mask,
        plane,
        (given("window_h")?, given("window_w")?),
    ))
}

/// Calibration windows over the unknowns of the largest kernel.
fn equations(l: &Look) -> f64 {
    let Ok(g) = geometry_of(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    let taps = g.patterns.iter().map(|p| p.taps.len()).max().unwrap_or(0);
    match taps * l.coils {
        0 => f64::INFINITY,
        n => g.block.windows(g.window) as f64 / n as f64,
    }
}

/// The share of the mask outside the calibration block that breaks its lattice.
pub(super) fn irregular(l: &Look) -> f64 {
    geometry_of(l.mask, l.plane, l.params)
        .map_or(f64::NAN, |g| off_lattice(l.mask, l.plane, g.block))
}

/// Unsampled points whose window holds no sample: they stay zero.
fn holes(l: &Look) -> f64 {
    let Ok(g) = geometry_of(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    (g.patterns.iter().filter(|p| p.taps.is_empty()))
        .map(|p| p.points.len())
        .sum::<usize>() as f64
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
    sampling: Sampling::LatticeWithCalibration,
    accel_limit: "none hard; noise amplification grows with the acceleration over the coil count",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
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
    fn of(mask: usize, coils: usize, plane: (usize, usize), geo: Arc<Geometry>) -> Self {
        let calib = Calib {
            coils,
            plane,
            window: geo.window,
            block: geo.block,
        };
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
    let y = i.y.kspace()?;
    // Sampled points are copied through, everything else starts at 0.
    s.copy(y, x)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), x)?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let mut geos = Vec::with_capacity(masks);
    for mask in i.geometry.chunks(hw).take(masks) {
        centre("grappa", mask, plane)?;
        let geo = geometry_of(mask, plane, p)?;
        let (window, block) = (geo.window, geo.block);
        if block.height < window.0 || block.width < window.1 {
            return Err(Error::Value(format!(
                "grappa: the fully sampled centre block is {} x {}, smaller than the window \
                 {} x {}",
                block.height, block.width, window.0, window.1
            )));
        }
        geos.push(geo);
    }
    let fits: Vec<Fit> = (geos.iter().enumerate())
        .map(|(m, g)| Fit::of(m, c.coils, plane, g.clone()))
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
        let most = |of: fn(&Fit) -> usize| fits.iter().map(of).max().unwrap_or(0);
        let mut gram = s.wide(most(|f| f.calib.unknowns() * f.calib.unknowns()))?;
        let mut scratch = s.solve_scratch(&syses)?;
        let mut windows = s.gram_scratch(&calibs)?;
        let mut weights = s.vector(most(|f| f.sys.weights()))?;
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
            let (ids, u) = (upload(s, &f.sys)?, f.calib.unknowns());
            s.calib_gram(&f.calib, range.clone(), y, &mut windows, &mut gram)?;
            let system = (&f.sys, &ids);
            s.ridge_solve(
                system,
                (u, lam),
                range.clone(),
                &gram,
                &mut scratch,
                &mut weights,
            )?;
            let peak = s.scalars(0.0)?;
            s.measure(Norm::Peak, (1, 1), (0, 0), &weights, &peak)?;
            let found = s.scalars(0.0)?;
            s.map(Op::Within, per(&peak), num(f64::MAX), &found)?;
            // A later mask's peak does not reach the items of an earlier one.
            s.map(Op::Max, per(&state), per(&found), &state)?;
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
                    (&weights, f.sys.start[k] as usize * f.sys.nt),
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
                    &weights,
                    x,
                )?;
            }
        }
    }
    let gain = amplification(s, c, y, &geos, lam)?;
    rec.put(s, Stat::GFactorP95, per(&gain))?;
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
