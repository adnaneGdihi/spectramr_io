//! `vcc_maps`: [`super::vcc`] with the coil maps of the doubled array, `S e^{i phi}` and its
//! conjugate, for a SENSE method. That needs an image that is real against the first maps; what is
//! left of its phase is measured on the calibration block, and a solve above the limit is refused.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Lead, Op, num, per, status};
use super::augment::Ops;
use super::calib::Ops as Calibration;
use super::geometry::{Block, centre, geometry};
use super::vcc::{AUGMENTED, augment};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};

/// The least calibration lines along a subsampled axis a phase estimate is made from.
const LINES: usize = 8;

const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        name: "smooth_phase",
        ty: Ty::Bool,
        default: Default::Required,
        must: Must::Any,
        doc: "True: the caller states that the image phase is smooth, with nothing finer \
              than the calibration block resolves. The solve cannot check it: phase it does not see makes \
              SENSE worse than without virtual coils.",
    },
    ParamSpec {
        name: "phase",
        ty: Ty::Text,
        default: Default::Text("calibration"),
        must: Must::OneOf(&["calibration", "maps"]),
        doc: "Where the image phase comes from: \"calibration\" estimates it from the calibration \
              block and puts it into the maps, \"maps\" says the maps given hold it already.",
    },
    ParamSpec {
        name: "max_phase_residual",
        ty: Ty::Number,
        default: Default::Number(0.3),
        must: Must::AtLeast(0.0),
        doc: "The largest ||Im x|| / ||x|| of the calibration image after the phase is taken out; \
              above it the solve is refused. With phase = \"calibration\" the phase of this \
              measurement comes from the inner half of the block. Phase finer than the block resolves \
              does not show in it.",
    },
];

const MAPS: OutputSpec = OutputSpec {
    name: "maps",
    real: false,
    unit: "1",
    dims: &[Dim::VirtualCoils, Dim::Plane],
};

/// The unit phase that was put into the maps: the image of a method run with them, times this, is
/// the image of the maps given.
const PHASE: OutputSpec = OutputSpec {
    name: "phase",
    real: false,
    unit: "1",
    dims: &[Dim::Plane],
};

pub static META: SolverMeta = SolverMeta {
    name: "vcc_maps",
    doc: "Virtual conjugate coils of k-space and coil maps, for a SENSE method: kspace holds the \
          coils and conj(y_c(-k)), maps S_c e^{i phi} and their conjugates. The mask must be its \
          own mirror. Needs a smooth image phase, which the caller states with smooth_phase. A method \
          run on the pair returns the image times conj(phase).",
    citation: "Blaimer et al., Magn Reson Med 61:93 (2009)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "virtual_conjugate_coils",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "none; the mask must satisfy M(k) = M(-k)",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[],
    arrays: &[],
    outputs: &[AUGMENTED, MAPS, PHASE],
    quality: &[],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    if !p.flag("smooth_phase")? {
        return Err(Error::Value(
            "vcc_maps: smooth_phase is false, and virtual conjugate coils need a smooth image \
             phase: the check on the calibration block does not see finer phase, with which SENSE \
             gets worse than without them"
                .into(),
        ));
    }
    // A single coil passes the maps requirement without them, and has none to double here.
    if !s.maps {
        return Err(Error::Value("vcc_maps: requires maps".into()));
    }
    Ok(())
}

/// A Hann taper over the centre `share` of `block`, and 1 along an axis the block covers.
fn taper(block: Block, (h, w): (usize, usize), share: f64) -> Vec<f32> {
    let axis = |n: usize, from: usize, len: usize| {
        if len == n {
            return vec![1.0; n];
        }
        let kept = ((len as f64 * share).round() as usize).clamp(1, len);
        // Symmetric about n / 2, as the block's own run is about it.
        let lo = (n / 2).saturating_sub(kept / 2).max(from);
        (0..n)
            .map(|i| match i.checked_sub(lo).filter(|&k| k < kept) {
                Some(k) => {
                    let a = std::f64::consts::TAU * (k + 1) as f64 / (kept + 1) as f64;
                    (0.5 - 0.5 * a.cos()) as f32
                }
                None => 0.0,
            })
            .collect::<Vec<f32>>()
    };
    let (rows, columns) = (
        axis(h, block.top, block.height),
        axis(w, block.left, block.width),
    );
    (rows.iter())
        .flat_map(|&r| columns.iter().map(move |&c| r * c))
        .collect()
}

/// The taper of every mask of the call, `(lead, h, w)`.
fn tapers<S: Ops>(i: &Inputs<S>, share: f64) -> Result<Vec<f32>> {
    let plane = (i.coils.grid.h, i.coils.grid.w);
    let masks = i.mask.1.items * i.mask.1.frames;
    let mut out = Vec::with_capacity(masks * plane.0 * plane.1);
    for mask in i.geometry.chunks(plane.0 * plane.1).take(masks) {
        centre("vcc_maps", mask, plane)?;
        let block = geometry(mask, plane, (None, None)).block;
        let short = |len: usize, n: usize| len < n.min(LINES);
        if short(block.height, plane.0) || short(block.width, plane.1) {
            return Err(Error::Value(format!(
                "vcc_maps: the fully sampled centre block is {} x {}, under {LINES} lines of a \
                 subsampled axis: too few to take the image phase from",
                block.height, block.width
            )));
        }
        out.extend(taper(block, plane, share));
    }
    Ok(out)
}

pub fn run<S: Ops + Calibration>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let [kspace, doubled, phase] = out else {
        return Err(Error::Runtime("vcc_maps: three outputs".into()));
    };
    augment("vcc_maps", s, &i, kspace)?;
    let c = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let maps = i
        .maps
        .as_ref()
        .ok_or_else(|| Error::Value("vcc_maps: requires maps".into()))?;
    let estimate = p.text("phase")? == "calibration";
    let y = i.y.kspace()?;
    let mut tmp = s.vector(c.data())?;
    let mut coil = s.vector(c.data())?;
    // The low-resolution image against the maps, from the centre `share` of the block.
    let mut low = |share: f64, x: &mut S::Vector| {
        let w = s.weights(&tapers(&i, share)?)?;
        s.copy(y, &mut coil)?;
        s.weigh(&c, (&w, i.mask.1), &mut coil)?;
        s.fft2c(plane, true, &mut coil, &mut tmp)?;
        s.combine(&c, maps, &coil, x)
    };
    let mut full = s.vector(c.image())?;
    low(1.0, &mut full)?;
    let mut rest = s.vector(c.image())?;
    if estimate {
        let mut inner = s.vector(c.image())?;
        low(0.5, &mut inner)?;
        let mut held = s.vector(c.image())?;
        s.unit(plane.0 * plane.1, &inner, &mut held)?;
        // combine() multiplies by the conjugate: the image as one coil against that phase.
        let one = Coils {
            coils: 1,
            maps: Lead {
                items: c.grid.items,
                frames: 1,
            },
            ..c
        };
        s.combine(&one, &held, &full, &mut rest)?;
        s.unit(plane.0 * plane.1, &full, phase)?;
    } else {
        s.copy(&full, &mut rest)?;
        let zero = s.vector(c.image())?;
        s.unit(plane.0 * plane.1, &zero, phase)?;
    }
    let mut imaginary = s.vector(c.image())?;
    s.imaginary(&rest, &mut imaginary)?;
    let (of, all) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.dot(&imaginary, &imaginary, &of)?;
    s.dot(&rest, &rest, &all)?;
    s.map(Op::Div, per(&of), per(&all), &of)?;
    s.map(Op::Sqrt, per(&of), num(0.0), &of)?;
    // Setup, once per call. A size probe reads nothing.
    let limit = p.number("max_phase_residual")?;
    let found = s.read(&of)?.unwrap_or_default();
    if let Some((item, v)) = found.iter().enumerate().find(|(_, v)| **v > limit) {
        return Err(Error::Value(format!(
            "vcc_maps: item {item} keeps ||Im x|| / ||x|| = {v:.3} of its calibration image after \
             the phase is taken out, above max_phase_residual = {limit}: virtual conjugate coils \
             would contradict the measured ones"
        )));
    }
    // S e^{i phi}, then its conjugate.
    let mut rotated = s.vector(c.data())?;
    s.expand(&c, maps, phase, &mut rotated)?;
    s.conjugate_coils(c.coils, plane, false, &rotated, doubled)?;
    rec.put(s, Stat::Residual, per(&of))?;
    rec.put(s, Stat::Status, num(status::CONVERGED))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
