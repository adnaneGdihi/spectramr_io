//! `l_plus_s`: FISTA on the pair `(L, S)` stacked as `2 E` frames, with `A (L + S)` for operator,
//! the nuclear norm on `L` and the x-f L1 norm on `S`.

use super::Ops;
use super::reg::{self, LowRank};
use super::shared::{FRAME, MULTI_FRAME, frames, no_signal};
use super::temporal::{self, TemporalL1, matrix};
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::fista::{FISTA, Fista, Options};
use crate::solvers::algo::power::Source;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP};
use crate::solvers::methods::{Inputs, Record, Stat, absolute};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE};
use crate::solvers::reg::Prox;
use crate::solvers::space::{Norm, Op, num, per};

const WEIGHTS: &[ParamSpec] = &[
    ParamSpec {
        name: "lam_low_rank",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of ||C(L)||_*, relative to the item's max |A^H y|. The nuclear norm needs \
              weights one to two orders above an L1 weight; try 0.1 to 1.",
    },
    ParamSpec {
        name: "lam_sparse",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of ||F S||_1, relative to the item's max |A^H y|.",
    },
    SCALE,
];

const LOW_RANK: OutputSpec = OutputSpec {
    name: "low_rank",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coupled, Dim::Plane],
};
const SPARSE: OutputSpec = OutputSpec {
    name: "sparse",
    ..LOW_RANK
};

pub static META: SolverMeta = SolverMeta {
    name: "l_plus_s",
    doc: "Low rank plus sparse: argmin 1/2 ||A (L + S) - y||^2 + lam_low_rank ||C(L)||_* + \
          lam_sparse ||F S||_1; image = L + S.",
    citation: "Otazo, Candes and Sodickson, Magn Reson Med 73:1125 (2015)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[reg::PAIR, temporal::PAIR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights],
    arrays: &[],
    outputs: &[IMAGE, LOW_RANK, SPARSE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHTS, OPTIONS, STOP],
    refuse: |s, _| frames("l_plus_s", s),
};

/// Moves the two halves of a stacked vector: `[I 0]`, `[0 I]`, `[I I]` and their transposes.
struct Halves<S: Ops> {
    low: S::Weights,
    sparse: S::Weights,
    sum: S::Weights,
    into_low: S::Weights,
    into_sparse: S::Weights,
    both: S::Weights,
    frames: usize,
    plane: (usize, usize),
}

impl<S: Ops> Halves<S> {
    fn new(s: &S, e: usize, plane: (usize, usize)) -> Result<Self> {
        let one = |on: bool| (f64::from(u8::from(on)), 0.0);
        let take = |from: usize| s.weights(&matrix(e, 2 * e, |r, c| one(c == from + r)));
        let put = |to: usize| s.weights(&matrix(2 * e, e, |r, c| one(r == to + c)));
        Ok(Halves {
            low: take(0)?,
            sparse: take(e)?,
            sum: s.weights(&matrix(e, 2 * e, |r, c| one(c % e == r)))?,
            into_low: put(0)?,
            into_sparse: put(e)?,
            both: s.weights(&matrix(2 * e, e, |r, c| one(r % e == c)))?,
            frames: e,
            plane,
        })
    }

    /// `E` frames out of `2 E`.
    fn take(&self, s: &S, m: &S::Weights, z: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let e = self.frames;
        s.mix_frames(m, (e, 2 * e), self.plane, z, x)
    }

    /// `2 E` frames out of `E`.
    fn put(&self, s: &S, m: &S::Weights, x: &S::Vector, z: &mut S::Vector) -> Result<()> {
        let e = self.frames;
        s.mix_frames(m, (2 * e, e), self.plane, x, z)
    }
}

/// `A (L + S)`.
struct Summed<S: Ops> {
    a: Sense<S>,
    h: Halves<S>,
    x: S::Vector,
    g: S::Vector,
}

impl<S: Ops> Operator<S> for Summed<S> {
    fn image_len(&self) -> usize {
        2 * self.a.image_len()
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn forward(&mut self, s: &S, z: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.h.take(s, &self.h.sum, z, &mut self.x)?;
        self.a.forward(s, &self.x, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, z: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, &mut self.g)?;
        self.h.put(s, &self.h.both, &self.g, z)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, z: &mut S::Vector) -> Result<()> {
        self.a.rhs(s, y, &mut self.g)?;
        self.h.put(s, &self.h.both, &self.g, z)
    }

    fn normal(&mut self, s: &S, z: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.h.take(s, &self.h.sum, z, &mut self.x)?;
        self.a.normal(s, &self.x, &mut self.g)?;
        self.h.put(s, &self.h.both, &self.g, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        z: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match z {
            Some(z) => {
                self.h.take(s, &self.h.sum, z, &mut self.x)?;
                self.a.misfit(s, Some(&self.x), y, out)
            }
            None => self.a.misfit(s, None, y, out),
        }
    }

    /// `||[I I]||^2 = 2`.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        let known = self.a.bound(s, out)?;
        s.map(Op::Mul, per(out), num(2.0), out)?;
        Ok(known)
    }
}

/// The two penalties, each on its half.
struct Separate<S: Ops> {
    low: LowRank<S>,
    sparse: TemporalL1<S>,
    h: Halves<S>,
    part: S::Vector,
    z: S::Vector,
    value: S::Scalars,
}

impl<S: Ops> Prox<S> for Separate<S> {
    fn value(&mut self, s: &S, z: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.h.take(s, &self.h.low, z, &mut self.part)?;
        self.low.value(s, &self.part, out)?;
        self.h.take(s, &self.h.sparse, z, &mut self.part)?;
        self.sparse.value(s, &self.part, &self.value)?;
        s.map(Op::Add, per(out), per(&self.value), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, z: &mut S::Vector) -> Result<()> {
        self.h.take(s, &self.h.low, z, &mut self.part)?;
        self.low.prox(s, step, &mut self.part)?;
        self.h.put(s, &self.h.into_low, &self.part, &mut self.z)?;
        self.h.take(s, &self.h.sparse, z, &mut self.part)?;
        self.sparse.prox(s, step, &mut self.part)?;
        self.h.put(s, &self.h.into_sparse, &self.part, z)?;
        s.axpby(num(1.0), &self.z, num(1.0), z)
    }
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (e, plane) = (g.frames, (g.h, g.w));
    let n = g.n();
    let a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let mut a = Summed {
        a,
        h: Halves::new(s, e, plane)?,
        x: s.vector(n)?,
        g: s.vector(n)?,
    };
    let mut b = s.vector(2 * n)?;
    let y = i.y.kspace()?;
    a.rhs(s, y, &mut b)?;
    let from = rec.norm2(s, &mut a, p.maybe("lipschitz")?)?;
    s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
    let (low, sparse) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let scale = rec.at(Stat::DataScale);
    absolute(s, p.number("lam_low_rank")?, p, scale, &low)?;
    absolute(s, p.number("lam_sparse")?, p, scale, &sparse)?;
    rec.put(s, Stat::Lam, per(&low))?;
    rec.put(s, Stat::LamSparse, per(&sparse))?;
    let step = rec.at(Stat::Step);
    s.map(Op::Div, num(1.0), per(rec.at(Stat::Lipschitz)), step)?;
    let mut r = Separate {
        low: LowRank::new(s, low, Tiling::new(e, plane, plane), None)?,
        sparse: TemporalL1::new(s, sparse, e, plane)?,
        h: Halves::new(s, e, plane)?,
        part: s.vector(n)?,
        z: s.vector(2 * n)?,
        value: s.scalars(0.0)?,
    };
    // L = A^H y, S = 0.
    let mut z = s.vector(2 * n)?;
    a.h.take(s, &a.h.low, &b, &mut a.x)?;
    a.h.put(s, &a.h.into_low, &a.x, &mut z)?;
    let o = Options {
        rule: p.rule(S::HOST)?,
        momentum: p.text("momentum")? == "nesterov",
        restart: p.text("restart")? == "gradient" || from == Source::PowerIteration,
    };
    let mut f = Fista::start(s, 2 * n, o, &b, step, &z)?;
    f.advance(s, o.rule.max_iter, (&mut a, &mut r), &b, step)?;
    s.copy(&f.x, &mut z)?;
    rec.gate(s, &f.gate)?;
    no_signal(s, rec.at(Stat::DataScale), rec)?;
    a.h.take(s, &a.h.sum, &z, &mut out[0])?;
    a.h.take(s, &a.h.low, &z, &mut out[1])?;
    a.h.take(s, &a.h.sparse, &z, &mut out[2])?;
    rec.objective(s, &mut a, (&z, y), Some(&mut r))
}
