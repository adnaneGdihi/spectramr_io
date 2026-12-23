//! `pruno`: the unsampled values of every coil are those on which the null operations of the
//! calibration block give as little as possible, by CG (PRUNO).

use super::super::algo::cg::{CG, Cg};
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::{Op, num, per, status};
use super::KSPACE;
use super::calib::Calib;
use super::geometry::{calibration_block, centre};
use super::noise::REDUCTION;
use super::nullspace::Ops;
use super::spirit_op::Spirit;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};
use std::ops::Range;

const fn window(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Int,
        default: Default::Int(5),
        must: Must::AtLeast(1.0),
        doc,
    }
}

const KERNEL: &[ParamSpec] = &[
    window("window_h", "Kernel height in grid samples."),
    window("window_w", "Kernel width in grid samples."),
    ParamSpec {
        name: "threshold",
        ty: Ty::Number,
        default: Default::Number(0.05),
        must: Must::Above(0.0),
        doc: "The singular values of the calibration matrix under this fraction of the largest \
              span the null space, from 3e-3, under which single precision cannot tell them, to under 1. \
              A block with none under it is an error.",
    },
];
const STOP: &[ParamSpec] = &stop(30, 1e-5, 1e-7);

/// The most the image-space matrices may take.
const KERNEL_LIMIT: usize = 8 << 30;

/// Under this the device's float32 eigenvalues and the host's float64 ones count differently.
const THRESHOLD: std::ops::Range<f64> = 3e-3..1.0;

fn refuse(shape: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    let t = p.number("threshold")?;
    if !THRESHOLD.contains(&t) {
        return Err(Error::Value(format!(
            "pruno: threshold must be from 3e-3, under which single precision cannot tell the \
             singular values apart, to under 1; got {t}"
        )));
    }
    let c = shape.coils;
    for (name, side) in [("window_h", c.grid.h), ("window_w", c.grid.w)] {
        let window = p.count(name)?;
        // Wider, several tap differences would fold onto one position of the image-space matrix.
        if 2 * window - 1 > side {
            return Err(Error::Value(format!(
                "pruno: {name} = {window} needs a plane of at least {} samples along it, got {side}",
                2 * window - 1
            )));
        }
    }
    let bytes = 16 * c.coils * c.coils * c.grid.h * c.grid.w * c.grid.items;
    if bytes > KERNEL_LIMIT {
        return Err(Error::Value(format!(
            "pruno: the image-space matrices of {} items x {1} x {1} coils need {2:.1} GiB, above \
             the limit of 8 GiB; solve fewer items per call or compress the coils",
            c.grid.items,
            c.coils,
            bytes as f64 / (1u64 << 30) as f64
        )));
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
    voxelwise: false,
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

/// `M` of every item, `(a, b, h, w)`, from the block of its mask.
fn matrices<S: Ops>(s: &S, i: &Inputs<S>, window: (usize, usize), rcond: f64) -> Result<S::Vector> {
    let c = i.coils;
    let (h, w) = (c.grid.h, c.grid.w);
    let (hw, items) = (h * w, c.grid.items);
    let masks = i.mask.1.items * i.mask.1.frames;
    let mut calibs = Vec::with_capacity(masks);
    for mask in i.geometry.chunks(hw).take(masks) {
        centre("pruno", mask, (h, w))?;
        let block = calibration_block(mask, (h, w), window);
        let calib = Calib {
            coils: c.coils,
            plane: (h, w),
            window,
            block,
        };
        // Fewer windows than unknowns leave null vectors the data never constrained.
        if block.height < window.0 || block.width < window.1 || calib.equations() < calib.unknowns()
        {
            return Err(Error::Value(format!(
                "pruno: the fully sampled centre block is {} x {} and holds {} windows of {} x {}; \
                 {} unknowns need as many",
                block.height,
                block.width,
                calib.equations(),
                window.0,
                window.1,
                calib.unknowns()
            )));
        }
        calibs.push(calib);
    }
    let per_item = c.coils * c.coils * hw;
    let mut out = s.vector(per_item)?;
    let u = calibs[0].unknowns();
    let mut gram = s.wide(u * u)?;
    let mut work = s.null_scratch(u)?;
    let mut windows = s.gram_scratch(&calibs)?;
    let y = i.y.kspace()?;
    for (m, calib) in calibs.iter().enumerate() {
        let range: Range<usize> = if masks == 1 { 0..items } else { m..m + 1 };
        s.calib_gram(calib, range.clone(), y, &mut windows, &mut gram)?;
        s.null_kernels(calib, rcond, range, &gram, &mut work, &mut out)?;
    }
    // ifft2c is orthonormal and the matrix carries no 1 / sqrt(hw).
    let mut tmp = s.vector(per_item)?;
    s.fft2c((h, w), true, &mut out, &mut tmp)?;
    s.scale(num((hw as f64).sqrt()), &mut out)?;
    Ok(out)
}

/// An item with data and no matrix has no null vector: said by name, once per call.
fn null_space_found<S: Ops>(s: &S, m: &S::Vector, data: &S::Vector, threshold: f64) -> Result<()> {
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
            "pruno: item {item} has no singular value of its calibration matrix under threshold = \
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
    let x = &mut out[0];
    let c = i.coils;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let threshold = p.number("threshold")?;
    let m = matrices(s, &i, window, threshold)?;
    let n = c.data();
    let mut data = s.vector(n)?;
    s.copy(i.y.kspace()?, &mut data)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut data)?;
    null_space_found(s, &m, &data, threshold)?;
    let others: Vec<f32> = i.geometry.iter().map(|v| 1.0 - v).collect();
    let free = Some((s.weights(&others)?, i.mask.1));
    let mut a = Spirit::new(s, c, m, free)?;
    // b = -P M y0.
    let mut b = s.vector(n)?;
    a.normal_matrix(s, &data, (false, false), &mut b)?;
    s.scale(num(-1.0), &mut b)?;
    let mut apply =
        |s: &S, v: &S::Vector, out: &mut S::Vector| a.normal_matrix(s, v, (true, false), out);
    let rule = p.rule(S::HOST)?;
    s.zero(x)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&*x, true))?;
    cg.advance(s, rule.max_iter, &mut apply, x)?;
    rec.gate(s, &cg.gate)?;
    s.axpby(num(1.0), &data, num(1.0), x)?;
    // x^H M x, the squared norm of the null operations on x.
    let mut r = s.vector(n)?;
    a.normal_matrix(s, x, (false, true), &mut r)?;
    s.dot(x, &r, rec.at(Stat::Objective))?;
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
    let (nan, state) = (s.scalars(0.0)?, rec.at(Stat::Status));
    s.map(Op::Sub, per(state), num(status::NONFINITE), &nan)?;
    s.map(Op::IsZero, per(&nan), num(0.0), &nan)?;
    s.map(Op::Gate, num(f64::NAN), per(&nan), &nan)?;
    for stat in [Stat::Residual, Stat::DataResidual] {
        s.map(Op::First, per(&nan), per(rec.at(stat)), rec.at(stat))?;
    }
    Ok(())
}
