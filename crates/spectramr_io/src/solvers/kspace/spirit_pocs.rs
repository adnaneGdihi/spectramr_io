//! `spirit_pocs`: SPIRiT as cycles of two maps on the coil images, the kernels' prediction and the
//! measured samples put back; `l1_spirit` puts a joint wavelet shrinkage between them.

use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::reg::Prox;
use super::super::space::{Coils, Op, num, per, status};
use super::super::splitting::pocs::{POCS, Pocs};
use super::super::splitting::pocs_pf::Data;
use super::KSPACE;
use super::geometry::{calibration_block, geometry};
use super::noise::{G_FACTOR, REDUCTION, amplification};
use super::spirit_op::kernels;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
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

pub const KERNEL: &[ParamSpec] = &[
    window("window_h", "Odd kernel height in grid samples."),
    window("window_w", "Odd kernel width in grid samples."),
    ParamSpec {
        name: "lam_kernel",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::AtLeast(0.0),
        doc: "The ridge of each kernel fit, lam_kernel ||A^H A||_F / unknowns.",
    },
];
/// Tested every cycle by default: the divergence watch needs the change of each.
pub const STOP: &[ParamSpec] = &{
    let mut p = stop(20, 1e-4, 1e-6);
    p[2].default = Default::Int(1);
    p
};

/// The most the two image-space kernel buffers may take.
const KERNEL_LIMIT: usize = 8 << 30;

pub fn refuse(shape: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    for name in ["window_h", "window_w"] {
        if p.count(name)?.is_multiple_of(2) {
            return Err(Error::Value(format!("spirit_pocs: {name} must be odd")));
        }
    }
    let c = shape.coils;
    let bytes = 16 * c.coils * c.coils * c.grid.h * c.grid.w * c.grid.items;
    if bytes > KERNEL_LIMIT {
        return Err(Error::Value(format!(
            "spirit_pocs: the image-space kernels of {} items x {1} x {1} coils need {2:.1} GiB, \
             above the limit of 8 GiB; solve fewer items per call or compress the coils",
            c.grid.items,
            c.coils,
            bytes as f64 / (1u64 << 30) as f64
        )));
    }
    Ok(())
}

/// Calibration windows over the unknowns of one coil's kernel.
pub fn equations(l: &Look) -> f64 {
    let (Ok(wh), Ok(ww)) = (l.params.count("window_h"), l.params.count("window_w")) else {
        return 0.0;
    };
    let block = calibration_block(l.mask, l.plane, (wh, ww));
    block.windows((wh, ww)) as f64 / (wh * ww * l.coils - 1).max(1) as f64
}

pub const QUALITY: &[QualityReq] = &[
    REDUCTION,
    QualityReq::new(
        "calibration_equations_per_unknown",
        Limit::AtLeast(2.0),
        equations,
    ),
    G_FACTOR,
];

pub static META: SolverMeta = SolverMeta {
    name: "spirit_pocs",
    doc: "SPIRiT by cyclic maps: every coil image is replaced by the kernels' prediction of it \
          from all coils, then the measured samples are put back. The prediction is no \
          projection, so this can diverge: max_iter regularises, and an item whose change rose at 5 \
          tests in a row ends as diverged with its iterate of the smallest change. The residual is \
          that of one cycle. Returns coil k-space.",
    citation: "Lustig & Pauly, Magn Reson Med 64:457 (2010)",
    family: Family::KspaceInterp,
    algorithm: POCS,
    operator: "spirit_consistency",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "none hard; with few coils the error grows at high acceleration",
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
    quality: QUALITY,
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[KERNEL, STOP],
    refuse,
};

/// `x = x + (G - I) x` on coil images, `G` the kernels' prediction.
struct Predict<S: crate::solvers::space::Space> {
    coils: Coils,
    kernels: S::Vector,
    part: S::Vector,
}

impl<S: Backend> Prox<S> for Predict<S> {
    fn value(&mut self, s: &S, _: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.map(Op::Add, num(0.0), num(0.0), out)
    }

    fn prox(&mut self, s: &S, _: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.expand(&self.coils, &self.kernels, x, &mut self.part)?;
        s.axpby(num(1.0), &self.part, num(1.0), x)
    }
}

/// The cycles of both methods; `between` runs after the prediction and before the data.
pub fn solve<S: Backend, E: Prox<S>>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
    between: impl FnOnce(&S, &S::Vector) -> Result<Option<E>>,
) -> Result<()> {
    let x = &mut out[0];
    let c = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let y = i.y.kspace()?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let lam = p.number("lam_kernel")?;
    let g = kernels(s, c, y, (i.geometry, masks), window, lam)?;
    let geos: Vec<_> = (i.geometry.chunks(c.grid.plane()).take(masks))
        .map(|mask| geometry(mask, plane, (None, None)))
        .collect();
    let gain = amplification(s, c, y, &geos, lam)?;
    rec.put(s, Stat::GFactorP95, per(&gain))?;
    let mut my = s.vector(c.data())?;
    s.copy(y, &mut my)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut my)?;
    let mut tmp = s.vector(c.data())?;
    let mut start = s.vector(c.data())?;
    s.copy(&my, &mut start)?;
    s.fft2c(plane, true, &mut start, &mut tmp)?;
    let mut extra = between(s, &start)?;
    let mut predict = Predict {
        // Both sets and coils are the data's coils: the kernels are the "maps".
        coils: Coils {
            sets: c.coils,
            maps: crate::solvers::space::Lead {
                items: c.grid.items,
                frames: 1,
            },
            ..c
        },
        kernels: g,
        part: s.vector(c.data())?,
    };
    let mut data = Data {
        coils: c,
        k: s.vector(c.data())?,
        mask: i.mask,
        my,
        tmp,
    };
    let rule = p.rule(S::HOST)?;
    let mut f = Pocs::start(s, c.data(), rule, &start)?.watched(s, c.data())?;
    {
        let mut maps: Vec<&mut dyn Prox<S>> = vec![&mut predict];
        if let Some(m) = extra.as_mut() {
            maps.push(m);
        }
        maps.push(&mut data);
        f.advance(s, rule.max_iter, &mut maps)?;
    }
    rec.gate(s, &f.gate)?;
    // The last map put the samples back: in k-space they are exactly the measured ones.
    s.copy(&f.x, x)?;
    s.fft2c(plane, false, x, &mut data.tmp)?;
    // An item whose kernel could not be fitted has no residual to report.
    let (nan, state) = (s.scalars(0.0)?, rec.at(Stat::Status));
    s.map(Op::Sub, per(state), num(status::NONFINITE), &nan)?;
    s.map(Op::IsZero, per(&nan), num(0.0), &nan)?;
    s.map(Op::Gate, num(f64::NAN), per(&nan), &nan)?;
    let res = rec.at(Stat::Residual);
    s.map(Op::First, per(&nan), per(res), res)
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, i, p, out, rec, |_, _| Ok(None::<Predict<S>>))
}
