//! `spirit`: every coil's k-space sample is a fixed combination of its window in all coils,
//! `k = G k`; the unsampled values minimise `||(G - I) x||^2` by CG.

use super::super::algo::cg::{CG, Cg};
use super::super::meta::*;
use super::super::ops::Operator;
use super::super::params::{Default, Must, ParamSpec, Params, stop};
use super::super::space::{Coils, Lead, Op, Space, num, per};
use super::KSPACE;
use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::calibration_block;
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

fn refuse(_: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    for name in ["window_h", "window_w"] {
        if p.count(name)?.is_multiple_of(2) {
            return Err(Error::Value(format!("spirit: {name} must be odd")));
        }
    }
    Ok(())
}

/// Calibration windows over the unknowns of one coil's kernel.
fn equations(l: &Look) -> f64 {
    let (Ok(wh), Ok(ww)) = (l.params.count("window_h"), l.params.count("window_w")) else {
        return 0.0;
    };
    let block = calibration_block(l.mask, l.plane);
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
    quality: &[QualityReq {
        name: "calibration_equations_per_unknown",
        limit: Limit::AtLeast(2.0),
        on_fail: OnFail::Warn,
        measure: equations,
    }],
    linear: false,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[KERNEL, STOP],
    refuse,
};

/// `A = (G - I) P` on coil k-space, `P` the weights of the free points when there are any.
pub struct Spirit<S: Space> {
    /// `sets` and `coils` are both the data's coils; the "maps" are `ghat - I`, one per item.
    c: Coils,
    kernels: S::Vector,
    free: Option<(S::Weights, Lead)>,
    held: S::Vector,
    image: S::Vector,
    tmp: S::Vector,
}

impl<S: Space> Spirit<S> {
    pub fn new(
        s: &S,
        data: Coils,
        kernels: S::Vector,
        free: Option<(S::Weights, Lead)>,
    ) -> Result<Self> {
        let c = kernel_coils(data);
        Ok(Spirit {
            held: s.vector(c.data())?,
            image: s.vector(c.data())?,
            tmp: s.vector(c.data())?,
            c,
            kernels,
            free,
        })
    }

    fn restrict(&self, s: &S, x: &mut S::Vector) -> Result<()> {
        match &self.free {
            Some((w, lead)) => s.weigh(&self.c, (w, *lead), x),
            None => Ok(()),
        }
    }

    /// `held = F^H x`, or `F^H P x`.
    fn load(&mut self, s: &S, x: &S::Vector, free: bool) -> Result<()> {
        s.copy(x, &mut self.held)?;
        if let (true, Some((w, lead))) = (free, &self.free) {
            s.weigh(&self.c, (w, *lead), &mut self.held)?;
        }
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, true, &mut self.held, &mut self.tmp)
    }

    /// `x = P F image`.
    fn store(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, false, x, &mut self.tmp)?;
        self.restrict(s, x)
    }

    /// `y = (G - I) x`, or of `P x`.
    fn consistency(&mut self, s: &S, x: &S::Vector, free: bool, y: &mut S::Vector) -> Result<()> {
        self.load(s, x, free)?;
        s.expand(&self.c, &self.kernels, &self.held, y)?;
        s.fft2c((self.c.grid.h, self.c.grid.w), false, y, &mut self.tmp)
    }

    /// `out = P (G - I)^H (G - I) x`, or of `P x`: the transform between the two cancels.
    fn gram(&mut self, s: &S, x: &S::Vector, free: bool, out: &mut S::Vector) -> Result<()> {
        self.load(s, x, free)?;
        s.expand(&self.c, &self.kernels, &self.held, &mut self.image)?;
        s.combine(&self.c, &self.kernels, &self.image, out)?;
        self.store(s, out)
    }
}

impl<S: Space> Operator<S> for Spirit<S> {
    fn image_len(&self) -> usize {
        self.c.data()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.consistency(s, x, true, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.held)?;
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, true, &mut self.held, &mut self.tmp)?;
        s.combine(&self.c, &self.kernels, &self.held, x)?;
        self.store(s, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.gram(s, x, true, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match x {
            Some(x) => {
                let mut r = s.vector(self.c.data())?;
                self.forward(s, x, &mut r)?;
                s.axpby(num(-1.0), y, num(1.0), &mut r)?;
                s.dot(&r, &r, out)
            }
            None => s.dot(y, y, out),
        }
    }

    fn bound(&mut self, _: &S, _: &S::Scalars) -> Result<bool> {
        Ok(false)
    }
}

/// The layout of the kernels and of their application: the data's coils as both map sets and coils.
fn kernel_coils(c: Coils) -> Coils {
    Coils {
        sets: c.coils,
        maps: Lead {
            items: c.grid.items,
            frames: 1,
        },
        ..c
    }
}

/// One kernel per coil over the whole window of all coils, but its own centre.
fn systems(c: &Calib) -> Systems {
    let mut sys = Systems::new(1);
    let u = c.unknowns() as u32;
    for coil in 0..c.coils {
        let own = c.column(c.centre(), coil);
        sys.push((0..u).filter(|&k| k != own), std::iter::once(own));
    }
    sys
}

/// Where a tap's weight lies in the plane whose inverse DFT is its share of `ghat`: at minus the
/// tap's offset from the centre `(h/2, w/2)`.
fn positions(c: &Calib) -> Vec<u32> {
    let ((h, w), (wh, ww)) = (c.plane, c.window);
    (0..wh * ww)
        .map(|t| {
            let i = (h / 2 + h + wh / 2 - t / ww) % h;
            let j = (w / 2 + w + ww / 2 - t % ww) % w;
            (i * w + j) as u32
        })
        .collect()
}

/// `ghat - I` of every item, `(source, target, h, w)`, fitted on the block of its mask.
pub fn kernels<S: Ops>(
    s: &S,
    coils: Coils,
    y: &S::Vector,
    (geometry, masks): (&[f32], usize),
    window: (usize, usize),
    lam: f64,
) -> Result<S::Vector> {
    let (h, w) = (coils.grid.h, coils.grid.w);
    let (hw, items) = (h * w, coils.grid.items);
    let mut fit = None;
    let per_item = coils.coils * coils.coils * hw;
    let mut out = s.vector(per_item)?;
    for (m, mask) in geometry.chunks(hw).take(masks).enumerate() {
        let range: Range<usize> = if masks == 1 { 0..items } else { m..m + 1 };
        let block = calibration_block(mask, (h, w));
        let calib = Calib {
            coils: coils.coils,
            plane: (h, w),
            window,
            block,
        };
        let need = calib.unknowns() - 1;
        if block.height < window.0 || block.width < window.1 || calib.equations() < need {
            return Err(Error::Value(format!(
                "spirit: the fully sampled centre block is {} x {} and holds {} windows of {} x \
                 {}; {need} unknowns need as many",
                block.height,
                block.width,
                calib.equations(),
                window.0,
                window.1
            )));
        }
        let (sys, u) = (systems(&calib), calib.unknowns());
        // Every mask has systems of one size, so the buffers are taken once.
        if fit.is_none() {
            fit = Some((
                upload(s, &sys)?,
                s.wide(u * u)?,
                s.solve_scratch(&sys)?,
                s.vector(sys.weights())?,
                s.indices(&positions(&calib))?,
            ));
        }
        let Some((ids, gram, scratch, weights, at)) = fit.as_mut() else {
            continue;
        };
        s.calib_gram(&calib, range.clone(), y, gram)?;
        s.ridge_solve((&sys, ids), (u, lam), range.clone(), gram, scratch, weights)?;
        let centre = h / 2 * w + w / 2;
        s.scatter(
            (&sys, ids),
            (coils.coils, hw, centre),
            at,
            range,
            weights,
            &mut out,
        )?;
    }
    // ifft2c is orthonormal and the transfer function carries no 1 / sqrt(hw).
    let mut tmp = s.vector(per_item)?;
    s.fft2c((h, w), true, &mut out, &mut tmp)?;
    s.scale(num((hw as f64).sqrt()), &mut out)?;
    Ok(out)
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
    let masks = i.mask.1.items * i.mask.1.frames;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let g = kernels(s, c, i.y, (i.geometry, masks), window, p.number("lam")?)?;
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
    s.copy(i.y, &mut data)?;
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
