//! `irgnm_t1`: the Look-Locker maps straight from k-space, `min ||M F C S(mss, m0, r) - y||` by the
//! iteratively regularised Gauss-Newton method. The penalty is about the start `(0, 0, r0)`.

use super::super::algo::irgnm::{IRGNM, Options, irgnm};
use super::super::algo::stop::Rule;
use super::super::ops::{NonlinOp, Operator, sense::Sense};
use super::super::space::{Op, num, per, status};
use super::b1::SIGNIFICANCE;
use super::{LlMaps, LlPart, LookLocker, Ops, record_valid};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, VALID, axis_array, axis_values, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};

/// The starting rate and the fit's variables, 1/s.
const RATE_START: f64 = 1.5;

const fn number(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Above(0.0),
        doc,
    }
}

const fn count(name: &'static str, default: i64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Int,
        default: Default::Int(default),
        must: Must::AtLeast(1.0),
        doc,
    }
}

const PARAMS: &[ParamSpec] = &[
    count("newton_steps", 12, "Gauss-Newton steps."),
    number(
        "alpha0",
        1.0,
        "The first regularisation weight, on data scaled to unit amplitude.",
    ),
    number("q", 0.5, "alpha is multiplied by q after each step."),
    count("cg_iter", 30, "Most CG iterations of one Newton step."),
    number(
        "cg_tol",
        0.1,
        "A step's CG ends at this residual relative to its right-hand side.",
    ),
    number("t1_min", 50.0, "Smallest valid T1, ms."),
    number("t1_max", 5000.0, "Largest valid T1, ms."),
    number(
        "margin",
        4.0,
        "A voxel's fitted energy must be this many times what noise reaches with chance \
         significance; empirical.",
    ),
    SIGNIFICANCE,
];

const EXIT: &[ParamSpec] = &[stop(1, 0.0, 0.0)[3]];

pub static META: SolverMeta = SolverMeta {
    name: "irgnm_t1",
    doc: "T1 maps from the k-space of a continuous Look-Locker readout, S(TI) = mss - (mss + m0) \
          exp(-TI/T1*), T1 = T1* m0 / mss, by regularised Gauss-Newton. The inner CG is \
          not reorthogonalised.",
    citation: "Wang et al., Magn Reson Med 79:730 (2018); Deichmann & Haase, J Magn Reson 96:608 \
               (1992)",
    family: Family::Nonlinear,
    algorithm: IRGNM,
    operator: "sense_cartesian",
    tier: 3,
    input_domain: Domain::Kspace,
    signal_model: Some("inversion_recovery"),
    voxelwise: false,
    coupled: &["transient"],
    required: &[Input::Mask, Input::Maps],
    arrays: &[axis_array(
        "ti",
        "ms",
        "Inversion time of every frame, at least 3 distinct.",
    )],
    outputs: &[map("t1", "ms"), M0, MSS, VALID],
    convergence: Convergence::None,
    params: &[PARAMS, EXIT],
    refuse,
    ..FIT
};

const M0: OutputSpec = complex("m0");
const MSS: OutputSpec = complex("mss");

const fn complex(name: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: false,
        unit: "as_input",
        dims: &[Dim::Plane],
    }
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let t = s.coils.grid.frames;
    let got = s.array("ti").map(|d| d[0]);
    let ordered = p.number("t1_min")? < p.number("t1_max")?;
    if !(3..=crate::solvers::fit::MAX_T).contains(&t)
        || got != Some(t)
        || !ordered
        || p.number("significance")? >= 1.0
    {
        return Err(Error::Value(format!(
            "irgnm_t1: needs k-space (..., T, C, H, W) with 3 <= T, one ti per frame, t1_min < \
             t1_max and significance < 1; got T = {t}, ti of length {got:?}"
        )));
    }
    Ok(())
}

/// `M F C S(u + base)`.
struct Model<S: Ops> {
    a: Sense<S>,
    job: LookLocker,
    times: S::Table,
    base: S::Vector,
    point: S::Vector,
    /// `e^{-t r}` of every frame at `point`.
    decay: S::Vector,
    series: S::Vector,
    /// The series back from the data, in [`NonlinOp::normal`].
    back: S::Vector,
}

impl<S: Ops> Model<S> {
    fn at(&mut self, s: &S, u: &S::Vector) -> Result<()> {
        s.copy(&self.base, &mut self.point)?;
        s.axpby(num(1.0), u, num(1.0), &mut self.point)?;
        s.look_locker(
            LlPart::Decay,
            &self.job,
            &self.times,
            &self.point,
            None,
            u,
            &mut self.decay,
        )
    }

    fn encode(&mut self, s: &S, part: LlPart, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        s.look_locker(
            part,
            &self.job,
            &self.times,
            &self.point,
            Some(&self.decay),
            x,
            &mut self.series,
        )?;
        self.a.forward(s, &self.series, y)
    }
}

impl<S: Ops> NonlinOp<S> for Model<S> {
    fn unknowns_len(&self) -> usize {
        3 * self.job.h_w
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn apply(&mut self, s: &S, u: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.at(s, u)?;
        self.encode(s, LlPart::Series, u, y)
    }

    fn linearise(&mut self, s: &S, u: &S::Vector) -> Result<()> {
        self.at(s, u)
    }

    fn jvp(&mut self, s: &S, d: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.encode(s, LlPart::Jvp, d, y)
    }

    fn vjp(&mut self, s: &S, r: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, r, &mut self.series)?;
        s.look_locker(
            LlPart::Adjoint,
            &self.job,
            &self.times,
            &self.point,
            Some(&self.decay),
            &self.series,
            x,
        )
    }

    fn normal(
        &mut self,
        s: &S,
        d: &S::Vector,
        x: &mut S::Vector,
        _between: &mut S::Vector,
    ) -> Result<()> {
        s.look_locker(
            LlPart::Jvp,
            &self.job,
            &self.times,
            &self.point,
            Some(&self.decay),
            d,
            &mut self.series,
        )?;
        self.a.normal(s, &self.series, &mut self.back)?;
        s.look_locker(
            LlPart::Adjoint,
            &self.job,
            &self.times,
            &self.point,
            Some(&self.decay),
            &self.back,
            x,
        )
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let seconds = axis_values(s, &i, ("irgnm_t1", "ti"), (3, 0.0))?
        .map(|t| t.iter().map(|t| 1e-3 * t).collect::<Vec<f64>>());
    let Inputs {
        coils,
        y,
        maps,
        mask,
        ..
    } = i;
    let (g, y) = (coils.grid, y.kspace()?);
    let (hw, frames) = (g.plane(), g.frames);
    // The largest sampling weight, for the count of what was measured.
    let peak = s.scalars(0.0)?;
    s.weight_peak((&mask.0, mask.1), (g.h, g.w), &peak)?;
    s.map(Op::Mul, per(&peak), per(&peak), &peak)?;
    let mut a = Sense::new(s, coils, maps, mask)?;
    let mut series = s.vector(a.image_len())?;
    let measured = s.scalars(0.0)?;
    a.measured(s, &measured)?;

    // The data scaled so that the zero-filled series has an rms of 0.5: amplitudes near 1.
    a.adjoint(s, y, &mut series)?;
    let scale = s.scalars(0.0)?;
    s.dot(&series, &series, &scale)?;
    s.map(Op::Sqrt, per(&scale), num(0.0), &scale)?;
    // An item of zeros stays zeros, not NaN.
    s.map(Op::Max, per(&scale), num(1e-30), &scale)?;
    s.map(
        Op::Div,
        num(0.5 * ((frames * hw) as f64).sqrt()),
        per(&scale),
        &scale,
    )?;
    let mut data = s.vector(a.data_len())?;
    s.copy(y, &mut data)?;
    s.scale(per(&scale), &mut data)?;

    let job = LookLocker { h_w: hw, frames };
    let mut base = s.vector(3 * hw)?;
    s.zero(&mut base)?;
    let mut start = s.vector(hw)?;
    s.fill(RATE_START, &mut start)?;
    s.part((&start, 0), (&mut base, 2 * hw), hw)?;
    let image = a.image_len();
    let mut model = Model {
        a,
        job,
        times: s.table(frames, seconds.as_deref())?,
        base,
        point: s.vector(3 * hw)?,
        decay: s.vector(image)?,
        back: s.vector(image)?,
        series,
    };
    let o = Options {
        steps: p.count("newton_steps")?,
        alpha: p.number("alpha0")?,
        q: p.number("q")?,
        rule: Rule {
            max_iter: p.count("cg_iter")?,
            tol: p.number("cg_tol")?,
            check_every: 1,
            early_exit: p.exits(S::HOST)?,
        }
        .checked()?,
    };
    let mut u = s.vector(3 * hw)?;
    s.zero(&mut u)?;
    // No reorthogonalisation: its complex projections would leak into the real rate.
    irgnm(s, &mut model, &data, o, &mut u, None)?;

    // `||A x - y||^2` in the scaled units, at the answer.
    model.at(s, &u)?;
    s.look_locker(
        LlPart::Series,
        &model.job,
        &model.times,
        &model.point,
        Some(&model.decay),
        &u,
        &mut model.series,
    )?;
    let squared = s.scalars(0.0)?;
    model.a.misfit(s, Some(&model.series), &data, &squared)?;
    let res = rec.at(Stat::DataResidual);
    s.map(Op::Sqrt, per(&squared), num(0.0), res)?;
    s.map(Op::Div, per(res), per(&scale), res)?;
    // `E_min = margin ln(1 / alpha) sigma^2 / f`: `sigma^2` the mean squared residual of a measured
    // element and `f` the measured share.
    let tail = (1.0 / p.number("significance")?).ln();
    let factor = p.number("margin")? * tail * model.a.data_len() as f64;
    let energy = s.scalars(0.0)?;
    s.map(Op::Mul, num(factor), per(&squared), &energy)?;
    s.map(Op::Mul, per(&energy), per(&peak), &energy)?;
    s.map(Op::Div, per(&energy), per(&measured), &energy)?;
    s.map(Op::Div, per(&energy), per(&measured), &energy)?;
    let back = s.scalars(0.0)?;
    s.map(Op::Div, num(1.0), per(&scale), &back)?;
    let job = LlMaps {
        h_w: hw,
        coils: coils.coils,
        map_items: coils.maps.items,
        map_frames: coils.maps.frames,
        t1: [p.number("t1_min")?, p.number("t1_max")?],
    };
    let maps = model
        .a
        .maps()
        .ok_or_else(|| Error::Value("irgnm_t1: requires maps".into()))?;
    let mut planes = s.vector(4 * hw)?;
    s.look_locker_maps(
        &job,
        &model.times,
        &model.point,
        maps,
        (&back, &energy),
        &mut planes,
    )?;
    s.unstack(hw, &planes, out)?;
    record_valid(s, &out[3], hw, rec)?;
    rec.put(s, Stat::Status, num(status::MAX_ITER))?;
    rec.put(s, Stat::Iterations, num(o.steps as f64))
}
