//! `nlinv`: image and coil maps together from undersampled Cartesian data, by the iteratively
//! regularised Gauss-Newton method on [`Nlinv`]. The image is `rho sqrt(sum_j |c_j|^2)` and the
//! maps `c_j` over that root: the product `rho c` is all the data fixes, so a global phase is free.
//!
//! `enlive` runs the same with several map sets.
//!
//! A step's CG reorthogonalises its residuals by one block Gram-Schmidt pass: without that, float32 loses conjugacy after about
//! 10 iterations and the iterate follows the rounding.

use super::super::algo::cg::Orthogonal;
use super::super::algo::irgnm::{IRGNM, Irgnm, Options};
use super::super::algo::stop::Rule;
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::ops::NonlinOp;
use super::super::params::stop;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{C32, Coils, Grid, Lead, Op, num, per, status};
use super::Ops;
use super::model::{Nlinv, sobolev};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

/// `early_exit` as [`stop`] declares it, for the inner solve.
pub(super) const EXIT: &[ParamSpec] = &[stop(1, 0.0, 0.0)[3]];

pub(super) const NEWTON: &[ParamSpec] = &[
    ParamSpec {
        name: "newton_steps",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Gauss-Newton steps: the regularisation. More fit more noise.",
    },
    ParamSpec {
        name: "alpha0",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::Above(0.0),
        doc: "The first regularisation weight, on data scaled to norm 100.",
    },
    ParamSpec {
        name: "q",
        ty: Ty::Number,
        default: Default::Number(0.5),
        must: Must::Above(0.0),
        doc: "alpha is multiplied by q after each step.",
    },
    ParamSpec {
        name: "sobolev_s",
        ty: Ty::Number,
        default: Default::Number(220.0),
        must: Must::AtLeast(0.0),
        doc: "s of the coil weight (1 + s |k|^2)^(-l/2).",
    },
    ParamSpec {
        name: "sobolev_l",
        ty: Ty::Number,
        default: Default::Number(32.0),
        must: Must::AtLeast(0.0),
        doc: "l of the coil weight.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(30),
        must: Must::AtLeast(1.0),
        doc: "Most CG iterations of one Newton step.",
    },
    ParamSpec {
        name: "cg_tol",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::AtLeast(0.0),
        doc: "A step's CG ends at this residual relative to its right-hand side.",
    },
];

/// The fraction of the central 8 x 8 block that is sampled.
fn centre(l: &Look) -> f64 {
    let (h, w) = l.plane;
    let (rows, cols) = (8.min(h), 8.min(w));
    let at = |r: usize, c: usize| l.mask[(h / 2 - rows / 2 + r) * w + w / 2 - cols / 2 + c];
    let seen: f32 = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| at(r, c)))
        .sum();
    f64::from(seen) / (rows * cols) as f64
}

const CENTRE: QualityReq = QualityReq::new("centre_sampled", Limit::AtLeast(1.0), centre);

const MAPS: OutputSpec = OutputSpec {
    name: "maps",
    real: false,
    unit: "",
    dims: &[Dim::Coils, Dim::Plane],
};

pub(super) fn no_maps(maps: bool) -> Result<()> {
    if maps {
        return Err(Error::Value(
            "nlinv estimates the coil maps itself and does not read maps".into(),
        ));
    }
    Ok(())
}

pub static META: SolverMeta = SolverMeta {
    name: "nlinv",
    doc: "Nonlinear inversion: image and Sobolev-smooth coil maps together, regularised by the \
          number of Gauss-Newton steps. The inner CG keeps min(cg_iter, 30) residuals on the data's \
          device: 79 MB per item for 4 coils at 256x256, 418 MB for 16 coils at 320x320.",
    citation: "Uecker et al., Magn Reson Med 60:674 (2008)",
    family: Family::Nonlinear,
    algorithm: IRGNM,
    operator: "nlinv",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::ImageAndCoils,
    output_domain: Domain::ImageAndCoils,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "needs a sampled centre; no calibration region",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[Input::Weights],
    arrays: &[],
    outputs: &[IMAGE, MAPS],
    quality: &[CENTRE],
    linear: false,
    convergence: Convergence::None,
    exact_prox: true,
    draws: false,
    params: &[NEWTON, EXIT],
    refuse: |s, _| no_maps(s.maps),
};

pub(super) fn options(p: &Params, host: bool) -> Result<Options> {
    Ok(Options {
        steps: p.count("newton_steps")?,
        alpha: p.number("alpha0")?,
        q: p.number("q")?,
        rule: Rule {
            max_iter: p.count("cg_iter")?,
            tol: p.number("cg_tol")?,
            check_every: 1,
            early_exit: p.exits(host)?,
        }
        .checked()?,
    })
}

pub(super) fn orthogonal<S: Ops>() -> Orthogonal<S> {
    Orthogonal {
        keep: S::keep,
        remove: S::remove,
    }
}

/// Of each map set, the image `rho sqrt(sum |c|^2) * back` and the maps `c` over that root from
/// the unknowns `u`.
pub(super) struct Split<S: Ops> {
    plane: S::Vector,
    coils: S::Vector,
    power: S::Vector,
}

impl<S: Ops> Split<S> {
    pub fn new(s: &S, dims: &Coils) -> Result<Self> {
        let hw = dims.grid.plane();
        Ok(Split {
            plane: s.vector(hw)?,
            coils: s.vector(dims.data())?,
            power: s.vector(hw)?,
        })
    }

    pub fn run(
        &mut self,
        s: &S,
        model: &mut Nlinv<S>,
        u: &S::Vector,
        back: &S::Scalars,
        (image, maps): (&mut S::Vector, &mut S::Vector),
    ) -> Result<()> {
        let dims = model.dims;
        let (hw, data) = (dims.grid.plane(), dims.data());
        let one = Coils { sets: 1, ..dims };
        model.coil_images(s, u)?;
        for m in 0..dims.sets {
            s.part((u, m * hw), (&mut self.plane, 0), hw)?;
            s.scale(per(back), &mut self.plane)?;
            s.part((model.maps(), m * data), (&mut self.coils, 0), data)?;
            s.combine(&one, &self.coils, &self.coils, &mut self.power)?;
            s.rss(&self.power, false, &mut self.plane)?;
            s.rss(&self.power, true, &mut self.coils)?;
            s.part((&self.plane, 0), (image, m * hw), hw)?;
            s.part((&self.coils, 0), (maps, m * data), data)?;
        }
        Ok(())
    }
}

pub fn run<S: super::super::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    invert(s, i, p, 1, &mut |_, _| Ok(()), out, rec)
}

/// The starting image of map set `m`: 1 for the first, then a ramp along the columns or the rows,
/// which separates the sets in the first step.
fn start(g: &Grid, m: usize) -> Vec<f32> {
    let ramp = |k: usize, n: usize| 2.0 * k as f32 / (n.max(2) - 1) as f32 - 1.0;
    (0..g.plane())
        .map(|e| match m {
            0 => 1.0,
            1 => ramp(e % g.w, g.w),
            _ => ramp(e / g.w, g.h),
        })
        .collect()
}

/// `sets` map sets on one frame; `after` sees the unknowns after every Newton step.
pub(super) fn invert<S: super::super::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    sets: usize,
    after: &mut dyn FnMut(&S, &mut S::Vector) -> Result<()>,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let dims = Coils {
        sets,
        maps: Lead {
            items: g.items,
            frames: 1,
        },
        ..i.coils
    };
    let w = sobolev(&g, p.number("sobolev_s")?, p.number("sobolev_l")?);
    let data = dims.data();
    let (mask, lead) = i.mask;
    // Data of norm 100, as alpha0 expects.
    let mut y = s.vector(data)?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&Coils { sets: 1, ..dims }, (&mask, lead), &mut y)?;
    let scale = s.scalars(0.0)?;
    s.dot(&y, &y, &scale)?;
    s.map(Op::Sqrt, per(&scale), num(0.0), &scale)?;
    s.map(Op::Div, num(100.0), per(&scale), &scale)?;
    s.scale(per(&scale), &mut y)?;

    let mut model = Nlinv::new(s, dims, (mask, lead), &w)?;
    let n = model.unknowns_len();
    let mut u = s.vector(n)?;
    // The start: the images of `start`, c^ = 0.
    let repeated: Vec<C32> = (0..g.items)
        .flat_map(|_| (0..sets).flat_map(|m| start(&g, m)))
        .map(|v| C32::new(v, 0.0))
        .collect();
    let mut images = s.vector(dims.image())?;
    s.load(&repeated, &mut images)?;
    s.part((&images, 0), (&mut u, 0), dims.image())?;
    let o = options(p, S::HOST)?;
    let mut solver = Irgnm::new(s, &model, o.rule, orthogonal::<S>())?;
    let mut alpha = o.alpha;
    for _ in 0..o.steps {
        let step = Options {
            steps: 1,
            alpha,
            ..o
        };
        solver.run(s, &mut model, &y, step, &mut u, None)?;
        after(s, &mut u)?;
        alpha *= o.q;
    }

    // The data residual, then the outputs.
    let mut r = s.vector(data)?;
    model.apply(s, &u, &mut r)?;
    s.axpby(num(-1.0), &y, num(1.0), &mut r)?;
    let res = rec.at(Stat::DataResidual);
    s.dot(&r, &r, res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)?;
    s.map(Op::Mul, per(res), num(0.01), res)?;

    let (image, maps) = out.split_at_mut(1);
    let back = s.scalars(0.0)?;
    s.map(Op::Div, num(1.0), per(&scale), &back)?;
    Split::new(s, &dims)?.run(s, &mut model, &u, &back, (&mut image[0], &mut maps[0]))?;
    rec.put(s, Stat::Status, num(status::MAX_ITER))?;
    rec.put(s, Stat::Iterations, num(o.steps as f64))
}
