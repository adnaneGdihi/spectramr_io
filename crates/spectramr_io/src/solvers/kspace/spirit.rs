//! `spirit`: every coil's k-space sample is a fixed combination of its window in all coils,
//! `k = G k`; the unsampled values minimise `||(G - I) x||^2` by CG.

use super::super::algo::cg::{CG, Cg};
use super::super::meta::*;
use super::super::ops::Operator;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::{Coef, Op, num, per, status};
use super::KSPACE;
use super::calib::Ops;
use super::geometry::{calibration_block, geometry};
use super::noise::{G_FACTOR, REDUCTION, amplification};
use super::spirit_op::{Spirit, kernels};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};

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
    window("window_h", "Odd kernel height in grid samples."),
    window("window_w", "Odd kernel width in grid samples."),
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(0.0),
        doc: "The ridge of each kernel fit, lam ||A^H A||_F / unknowns.",
    },
    ParamSpec {
        name: "dc_weight",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "None: sampled points are held. A value w: they are free and w ||M x - y||^2 is added.",
    },
];
const STOP: &[ParamSpec] = &stop(30, 1e-5, 1e-7);

/// The most the two image-space kernel buffers may take. The solve keeps them for every item.
const KERNEL_LIMIT: usize = 8 << 30;

fn refuse(shape: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    for name in ["window_h", "window_w"] {
        if p.count(name)?.is_multiple_of(2) {
            return Err(Error::Value(format!("spirit: {name} must be odd")));
        }
    }
    let c = shape.coils;
    let (h, w, n) = (c.grid.h, c.grid.w, c.grid.items);
    let bytes = 16 * c.coils * c.coils * h * w * n;
    if bytes > KERNEL_LIMIT {
        return Err(Error::Value(format!(
            "spirit: the image-space kernels of {n} items x {0} x {0} coils x {h} x {w} need \
             {1:.1} GiB, above the limit of 8 GiB; solve fewer items per call or compress the \
             coils",
            c.coils,
            bytes as f64 / (1u64 << 30) as f64
        )));
    }
    Ok(())
}

/// Calibration windows over the unknowns of one coil's kernel.
fn equations(l: &Look) -> f64 {
    let (Ok(wh), Ok(ww)) = (l.params.count("window_h"), l.params.count("window_w")) else {
        return 0.0;
    };
    let block = calibration_block(l.mask, l.plane, (wh, ww));
    block.windows((wh, ww)) as f64 / (wh * ww * l.coils - 1).max(1) as f64
}

pub static META: SolverMeta = SolverMeta {
    name: "spirit",
    doc: "Self-consistent k-space reconstruction: kernels fitted on the fully sampled centre block \
          predict every coil sample from its neighbours in all coils, and CG finds the unsampled \
          values that satisfy that prediction best. The prediction wraps at the k-space edges. \
          Returns coil k-space; iterations are a regulariser at high acceleration.",
    citation: "Lustig & Pauly, Magn Reson Med 64:457 (2010)",
    family: Family::KspaceInterp,
    algorithm: CG,
    operator: "spirit_consistency",
    regularisers: &[],
    tier: 2,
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
        G_FACTOR,
    ],
    linear: false,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[KERNEL, STOP],
    refuse,
};

/// The status and residual from the true defect `b - A x`: a recurrence alone never converges an
/// item, and a non-finite defect is reported as such.
fn confirm<S: Ops>(
    s: &S,
    rec: &Record<S>,
    defect: &S::Vector,
    b: &S::Vector,
    tol: f64,
) -> Result<()> {
    let (rr, bb) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.dot(defect, defect, &rr)?;
    s.dot(b, b, &bb)?;
    let limit = Coef {
        k: tol * tol,
        s: Some(&bb),
    };
    let (met, demote, conv) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    s.map(Op::Within, per(&rr), limit, &met)?;
    let state = rec.at(Stat::Status);
    s.map(Op::Sub, per(state), num(status::CONVERGED), &conv)?;
    s.map(Op::IsZero, per(&conv), num(0.0), &conv)?;
    s.map(Op::IsZero, per(&met), num(0.0), &demote)?;
    s.map(Op::Mul, per(&demote), per(&conv), &demote)?;
    s.map(Op::IsZero, per(&demote), num(0.0), &demote)?;
    s.map(Op::Gate, per(state), per(&demote), state)?;
    s.map(Op::Gt, per(&met), num(status::BREAKDOWN), &conv)?;
    s.map(Op::Gate, per(&met), per(&conv), &met)?;
    s.map(Op::Max, per(state), per(&met), state)?;
    let res = rec.at(Stat::Residual);
    s.map(Op::Div, per(&rr), per(&bb), res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)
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
    let y = i.y.kspace()?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let g = kernels(s, c, y, (i.geometry, masks), window, p.number("lam")?)?;
    // The g-factor is that of the mask's interpolation weights, fitted here for this report.
    let plane = (c.grid.h, c.grid.w);
    let geos: Vec<_> = (i.geometry.chunks(c.grid.plane()).take(masks))
        .map(|mask| geometry(mask, plane, (None, None)))
        .collect();
    let gain = amplification(s, c, y, &geos, p.number("lam")?)?;
    rec.put(s, Stat::GFactorP95, per(&gain))?;
    let weight = p.maybe("dc_weight")?;
    let free = match weight {
        Some(_) => None,
        None => {
            let others: Vec<f32> = i.geometry.iter().map(|v| 1.0 - v).collect();
            Some((s.weights(&others)?, i.mask.1))
        }
    };
    let n = c.data();
    let mut data = s.vector(n)?;
    s.copy(y, &mut data)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut data)?;
    let mut a = Spirit::new(s, c, g, free)?;
    let mut b = s.vector(n)?;
    match weight {
        // b = w M y.
        Some(w) => {
            s.copy(&data, &mut b)?;
            s.scale(num(w), &mut b)?;
        }
        // b = -P (G - I)^H (G - I) y0.
        None => {
            a.gram(s, &data, false, &mut b)?;
            s.scale(num(-1.0), &mut b)?;
        }
    }
    let mut sampled = s.vector(if weight.is_some() { n } else { 0 })?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.normal(s, v, out)?;
        if let Some(w) = weight {
            s.copy(v, &mut sampled)?;
            s.weigh(&c, (&i.mask.0, i.mask.1), &mut sampled)?;
            s.axpby(num(w), &sampled, num(1.0), out)?;
        }
        Ok(())
    };
    let rule = p.rule(S::HOST)?;
    s.zero(x)?;
    let mut cg = Cg::start(s, n, rule, &mut apply, &b, (&*x, true))?;
    cg.advance(s, rule.max_iter, &mut apply, x)?;
    rec.gate(s, &cg.gate)?;
    let mut defect = s.vector(n)?;
    apply(s, x, &mut defect)?;
    s.axpby(num(1.0), &b, num(-1.0), &mut defect)?;
    confirm(s, rec, &defect, &b, rule.tol)?;
    if weight.is_none() {
        s.axpby(num(1.0), &data, num(1.0), x)?;
    }
    // ||(G - I) x||^2, plus w ||M x - y||^2, and the data residual ||M x - y|| / ||y||.
    let mut r = s.vector(n)?;
    a.consistency(s, x, false, &mut r)?;
    s.dot(&r, &r, rec.at(Stat::Objective))?;
    s.copy(x, &mut r)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut r)?;
    s.axpby(num(-1.0), &data, num(1.0), &mut r)?;
    let (misfit, norm) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.dot(&r, &r, &misfit)?;
    s.dot(&data, &data, &norm)?;
    if let Some(w) = weight {
        let j = rec.at(Stat::Objective);
        let term = s.scalars(0.0)?;
        s.map(Op::Mul, per(&misfit), num(w), &term)?;
        s.map(Op::Add, per(j), per(&term), j)?;
    }
    let res = rec.at(Stat::DataResidual);
    s.map(Op::Div, per(&misfit), per(&norm), res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)
}
