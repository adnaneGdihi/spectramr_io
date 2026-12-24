//! `pruno`: the unsampled values of every coil are those on which the null operations of the
//! calibration block give as little as possible, by CG (PRUNO).

use super::super::algo::cg::{CG, Cg};
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::{Op, num, per, status};
use super::KSPACE;
use super::blocks::{calibrations, largest_calibrations, mirrored_calibrations};
use super::calib::Calib;
use super::geometry::calibration_block;
use super::mirrored::{self, Normal};
use super::noise::REDUCTION;
use super::nullspace::Ops;
use super::spirit::{kernels_fit, window};
use super::spirit_op::Spirit;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::types::Coils;
use std::ops::Range;

const KERNEL: &[ParamSpec] = &kernel(0.05);
pub(super) const STOP: &[ParamSpec] = &stop(30, 1e-5, 1e-7);

/// The window and the threshold, whose default `ac_loraks` sets itself.
pub(super) const fn kernel(threshold: f64) -> [ParamSpec; 3] {
    [
        window("window_h", "Kernel height in grid samples."),
        window("window_w", "Kernel width in grid samples."),
        ParamSpec {
            name: "threshold",
            ty: Ty::Number,
            default: Default::Number(threshold),
            must: Must::Above(0.0),
            doc: "The singular values of the calibration matrix under this fraction of the largest \
                  span the null space, from 3e-3, under which single precision cannot tell them, \
                  to under 1. A block with none under it is an error.",
        },
    ]
}

/// Under this the device's float32 eigenvalues and the host's float64 ones count differently.
const THRESHOLD: std::ops::Range<f64> = 3e-3..1.0;

fn refuse(shape: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    refuse_as("pruno", shape, p)?;
    kernels_fit("pruno", shape.coils)
}

/// The refusals `ac_loraks` shares.
pub(super) fn refuse_as(
    name: &str,
    shape: &crate::solvers::check::Shape,
    p: &Params,
) -> Result<()> {
    let t = p.number("threshold")?;
    if !THRESHOLD.contains(&t) {
        return Err(Error::Value(format!(
            "{name}: threshold must be from 3e-3, under which single precision cannot tell the \
             singular values apart, to under 1; got {t}"
        )));
    }
    let c = shape.coils;
    for (side_name, side) in [("window_h", c.grid.h), ("window_w", c.grid.w)] {
        let window = p.count(side_name)?;
        // Wider, several tap differences would fold onto one position of the image-space matrix.
        if 2 * window - 1 > side {
            return Err(Error::Value(format!(
                "{name}: {side_name} = {window} needs a plane of at least {} samples along it, got {side}",
                2 * window - 1
            )));
        }
    }
    Ok(())
}

/// Calibration windows over the unknowns.
fn equations(l: &Look) -> f64 {
    let (Ok(wh), Ok(ww)) = (l.params.count("window_h"), l.params.count("window_w")) else {
        return 0.0;
    };
    let block = calibration_block(l.mask, l.plane, (wh, ww));
    block.windows((wh, ww)) as f64 / (wh * ww * l.coils).max(1) as f64
}

pub static META: SolverMeta = SolverMeta {
    name: "pruno",
    doc: "PRUNO: the null vectors of the calibration matrix of the fully sampled centre block are \
          kernels that give nothing on consistent coil data, and CG finds the unsampled values on \
          which they give least. The kernels wrap at the k-space edges. Returns coil k-space.",
    citation: "Zhang et al., Magn Reson Med 66:1131 (2011)",
    family: Family::KspaceInterp,
    algorithm: CG,
    operator: "pruno_null_operations",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "none hard; with few coils the error grows with the iterations at high \
                  acceleration",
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
    arrays: &[],
    outputs: &[KSPACE],
    quality: &[
        REDUCTION,
        QualityReq::new(
            "calibration_equations_per_unknown",
            Limit::AtLeast(2.0),
            equations,
        ),
    ],
    linear: false,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[KERNEL, STOP],
    refuse,
};

/// `[y, conj mirrored y]`, the symmetric masks and every item's mirror centre, which a device's
/// measuring pass does not have.
pub(super) type Stacked<'a, V> = (&'a V, &'a [f32], Option<&'a [(usize, usize)]>);

/// `M` of every item, `(a, b, h, w)`, from the block of its mask; with `stacked` the data are
/// `[y, conj mirrored y]` under `c` with twice the coils, the block around the item's centre in
/// the symmetric mask.
pub(super) fn matrices<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    (name, c): (&str, Coils),
    (window, rcond): ((usize, usize), f64),
    stacked: Option<Stacked<S::Vector>>,
) -> Result<S::Vector> {
    let (h, w) = (c.grid.h, c.grid.w);
    let (hw, items) = (h * w, c.grid.items);
    let (y, geometry) = match stacked {
        Some((y, geometry, _)) => (y, geometry),
        None => (i.y.kspace()?, i.geometry),
    };
    // The measuring pass grams by the user's masks: the symmetric ones need the centres.
    let geometry = match stacked {
        Some((.., None)) => i.geometry,
        _ => geometry,
    };
    let masks = geometry.len() / hw;
    // Fewer windows than unknowns leave null vectors the data never constrained.
    let need = |c: &Calib| c.unknowns();
    let calibs = match stacked {
        Some((.., Some(centres))) => {
            let both = (geometry, i.geometry);
            mirrored_calibrations(name, c, both, centres, window, need)?
        }
        Some((.., None)) => largest_calibrations(name, c, i.geometry, window, need)?,
        None => calibrations(name, c, (geometry, masks), window, need)?,
    };
    let per_item = c.coils * c.coils * hw;
    let mut out = s.vector(per_item)?;
    let u = calibs[0].unknowns();
    let mut gram = s.wide(u * u)?;
    let mut work = s.null_scratch(u)?;
    let mut windows = s.gram_scratch(&calibs)?;
    for (m, calib) in calibs.iter().enumerate() {
        let range: Range<usize> = if masks == 1 { 0..items } else { m..m + 1 };
        s.calib_gram(calib, range, y, &mut windows, &mut gram)?;
    }
    // The blocks differ between masks and the systems do not: one call for every item.
    s.null_kernels(&calibs[0], rcond, &gram, &mut work, &mut out)?;
    // ifft2c is orthonormal and the matrix carries no 1 / sqrt(hw).
    let mut tmp = s.vector(per_item)?;
    s.fft2c((h, w), true, &mut out, &mut tmp)?;
    s.scale(num((hw as f64).sqrt()), &mut out)?;
    Ok(out)
}

/// An item with data and no matrix has no null vector: said by name, once per call.
pub(super) fn null_space_found<S: Ops>(
    s: &S,
    name: &str,
    m: &S::Vector,
    data: &S::Vector,
    threshold: f64,
) -> Result<()> {
    let (size, signal) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.dot(m, m, &size)?;
    s.dot(data, data, &signal)?;
    // NONFINITE for a NaN matrix, 0 otherwise.
    s.map(Op::Within, per(&size), num(-1.0), &size)?;
    s.map(Op::Gate, per(&size), per(&signal), &size)?;
    let found = s.read(&size)?.unwrap_or_default();
    match found.iter().position(|&v| v == status::NONFINITE) {
        None => Ok(()),
        Some(item) => Err(Error::Value(format!(
            "{name}: item {item} has no singular value of its calibration matrix under threshold = \
             {threshold} of the largest, so it has no null operation: raise threshold (or the \
             calibration block holds non-finite values)"
        ))),
    }
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    fill(s, i, p, out, rec, false)
}

pub(super) fn fill<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
    mirrored: bool,
) -> Result<()> {
    let x = &mut out[0];
    let c = i.coils;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let threshold = p.number("threshold")?;
    let name = if mirrored { "ac_loraks" } else { "pruno" };
    let n = c.data();
    let mut data = s.vector(n)?;
    s.copy(i.y.kspace()?, &mut data)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut data)?;
    // The unknown is x itself, or `[x, v]` for the mirrored form; `start` holds the data in it.
    let (mut a, start) = if mirrored {
        let (a, start) = mirrored::setup(s, &i, &data, (window, threshold), rec)?;
        (a, Some(start))
    } else {
        let others: Vec<f32> = i.geometry.iter().map(|v| 1.0 - v).collect();
        let free = (s.weights(&others)?, i.mask.1);
        let m = matrices(s, &i, (name, c), (window, threshold), None)?;
        null_space_found(s, name, &m, &data, threshold)?;
        let a = Normal {
            spirit: Spirit::new(s, c, m, Some(free))?,
            mirror: None,
        };
        (a, None)
    };
    let len = if mirrored { 2 * n } else { n };
    let mut unknown = if mirrored { Some(s.vector(len)?) } else { None };
    let start = start.as_ref().unwrap_or(&data);
    let u = unknown.as_mut().unwrap_or(x);
    // b = -P M y0.
    let mut b = s.vector(len)?;
    a.apply(s, start, (false, false), &mut b)?;
    s.scale(num(-1.0), &mut b)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| a.apply(s, v, (true, false), out);
    let rule = p.rule(S::HOST)?;
    s.zero(u)?;
    let mut cg = Cg::start(s, len, rule, &mut apply, &b, (&*u, true))?;
    cg.advance(s, rule.max_iter, &mut apply, u)?;
    rec.gate(s, &cg.gate)?;
    s.axpby(num(1.0), start, num(1.0), u)?;
    // ||N z||^2 = u^H M u; the mirrored apply returns half of E^H M E u.
    let mut r = s.vector(len)?;
    a.apply(s, u, (false, true), &mut r)?;
    if mirrored {
        s.scale(num(2.0), &mut r)?;
    }
    s.dot(u, &r, rec.at(Stat::Objective))?;
    if let (Some(u), Some(m)) = (&unknown, &mut a.mirror) {
        s.stack(&m.g, (&m.row, &m.col), u, u, &mut m.z)?;
        s.fold(&m.g, (&m.row, &m.col), &m.z, x)?;
    }
    let mut r = s.vector(n)?;
    s.copy(x, &mut r)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut r)?;
    s.axpby(num(-1.0), &data, num(1.0), &mut r)?;
    let (misfit, norm) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.dot(&r, &r, &misfit)?;
    s.dot(&data, &data, &norm)?;
    let res = rec.at(Stat::DataResidual);
    s.map(Op::Div, per(&misfit), per(&norm), res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)?;
    // An item without a null space has no matrix and no residual to report.
    rec.unreported_where_nonfinite(s, &[Stat::Residual, Stat::DataResidual])
}
