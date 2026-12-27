//! `spirit_pocs`: SPIRiT as cycles of two maps on the coil images, the kernels' prediction and the
//! measured samples put back; `l1_spirit` puts a joint wavelet shrinkage between them.

use super::super::check::Shape;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::reg::Prox;
use super::super::space::{Coils, Op, num, per};
use super::super::splitting::pocs::{POCS, Pocs};
use super::super::splitting::pocs_pf::Data;
use super::KSPACE;
use super::calib::Ops;
use super::fitting::Source;
use super::geometry::geometry;
use super::noise::{G_FACTOR, REDUCTION, amplification};
use super::spirit::{equations, refuse_kernel, window};
use super::spirit_op::kernels;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::methods::{Inputs, Record, Stat};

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

fn refuse(shape: &Shape, p: &Params) -> Result<()> {
    refuse_kernel("spirit_pocs", shape, p)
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

/// The kernels of `KERNEL`'s options as [`kernels`] returns them, with the g-factor of the mask's
/// interpolation weights in the record.
pub(in crate::solvers) fn fitted<S: Ops>(
    name: &str,
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    rec: &Record<S>,
) -> Result<S::Vector> {
    let (c, y) = (i.coils, i.y.kspace()?);
    let masks = i.mask.1.items * i.mask.1.frames;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let lam = p.number("lam_kernel")?;
    let g = kernels(name, s, c, y, (i.geometry, masks), window, lam)?;
    let geos: Vec<_> = (i.geometry.chunks(c.grid.plane()).take(masks))
        .map(|mask| geometry(mask, (c.grid.h, c.grid.w), (None, None)))
        .collect();
    let gain = amplification(s, c, &Source::own(y), &geos, lam)?;
    rec.put(s, Stat::GFactorP95, per(&gain))?;
    Ok(g)
}

/// The cycles of both methods; `between` runs after the prediction and before the data.
pub fn solve<S: Backend, E: Prox<S>>(
    name: &str,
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
    let g = fitted(name, s, &i, p, rec)?;
    let mut my = s.vector(c.data())?;
    s.copy(y, &mut my)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut my)?;
    let mut tmp = s.vector(c.data())?;
    // The start is built where the result goes.
    s.copy(&my, x)?;
    s.fft2c(plane, true, x, &mut tmp)?;
    let mut extra = between(s, x)?;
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
    let mut data = Data::new(s, c, i.mask, my, tmp)?;
    let rule = p.rule(S::HOST)?;
    let mut f = Pocs::start(s, c.data(), rule, x)?.watched(s, c.data())?;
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
    rec.unreported_where_nonfinite(s, &[Stat::Residual])
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let between = |_: &S, _: &S::Vector| Ok(None::<Predict<S>>);
    solve("spirit_pocs", s, i, p, out, rec, between)
}
