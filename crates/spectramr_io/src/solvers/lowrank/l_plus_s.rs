//! `l_plus_s`: FISTA on the pair `(L, S)` stacked as `2 E` frames, with `A (L + S)` for operator,
//! the nuclear norm on `L` and the x-f L1 norm on `S`.

use super::reg::{self, LowRank};
use super::shared::{FRAME, MULTI_FRAME, frames};
use super::temporal::{self, TemporalL1};
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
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
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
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

/// The two halves `L`, `S` of a stacked vector, `n` elements of an item each.
struct Halves {
    n: usize,
}

const LOW: usize = 0;
const SPARSE_HALF: usize = 1;

impl Halves {
    /// `x = z[half]`.
    fn take<S: Backend>(&self, s: &S, half: usize, z: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.part((z, half * self.n), (x, 0), self.n)
    }

    /// `z[half] = x`, the other half left alone.
    fn put<S: Backend>(&self, s: &S, half: usize, x: &S::Vector, z: &mut S::Vector) -> Result<()> {
        s.part((x, 0), (z, half * self.n), self.n)
    }

    /// `x = L + S`.
    fn sum<S: Backend>(
        &self,
        s: &S,
        z: &S::Vector,
        (part, x): (&mut S::Vector, &mut S::Vector),
    ) -> Result<()> {
        self.take(s, LOW, z, x)?;
        self.take(s, SPARSE_HALF, z, part)?;
        s.axpby(num(1.0), part, num(1.0), x)
    }

    /// `z = (x, x)`.
    fn both<S: Backend>(&self, s: &S, x: &S::Vector, z: &mut S::Vector) -> Result<()> {
        self.put(s, LOW, x, z)?;
        self.put(s, SPARSE_HALF, x, z)
    }
}

/// `A (L + S)`.
struct Summed<S: Backend> {
    a: Sense<S>,
    h: Halves,
    x: S::Vector,
    g: S::Vector,
}

impl<S: Backend> Operator<S> for Summed<S> {
    fn image_len(&self) -> usize {
        2 * self.a.image_len()
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn forward(&mut self, s: &S, z: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.h.sum(s, z, (&mut self.g, &mut self.x))?;
        self.a.forward(s, &self.x, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, z: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, &mut self.g)?;
        self.h.both(s, &self.g, z)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, z: &mut S::Vector) -> Result<()> {
        self.a.rhs(s, y, &mut self.g)?;
        self.h.both(s, &self.g, z)
    }

    fn normal(&mut self, s: &S, z: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.h.sum(s, z, (&mut self.g, &mut self.x))?;
        self.a.normal(s, &self.x, &mut self.g)?;
        self.h.both(s, &self.g, out)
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
                self.h.sum(s, z, (&mut self.g, &mut self.x))?;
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
struct Separate<S: Backend> {
    low: LowRank<S>,
    sparse: TemporalL1<S>,
    h: Halves,
    part: S::Vector,
    value: S::Scalars,
}

impl<S: Backend> Prox<S> for Separate<S> {
    fn value(&mut self, s: &S, z: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.h.take(s, LOW, z, &mut self.part)?;
        self.low.value(s, &self.part, out)?;
        self.h.take(s, SPARSE_HALF, z, &mut self.part)?;
        self.sparse.value(s, &self.part, &self.value)?;
        s.map(Op::Add, per(out), per(&self.value), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, z: &mut S::Vector) -> Result<()> {
        self.h.take(s, LOW, z, &mut self.part)?;
        self.low.prox(s, step, &mut self.part)?;
        self.h.put(s, LOW, &self.part, z)?;
        self.h.take(s, SPARSE_HALF, z, &mut self.part)?;
        self.sparse.prox(s, step, &mut self.part)?;
        self.h.put(s, SPARSE_HALF, &self.part, z)
    }
}

pub fn run<S: Backend>(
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
        h: Halves { n },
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
        h: Halves { n },
        part: s.vector(n)?,
        value: s.scalars(0.0)?,
    };
    // L = A^H y, S = 0.
    let mut z = s.vector(2 * n)?;
    a.h.take(s, LOW, &b, &mut a.x)?;
    a.h.put(s, LOW, &a.x, &mut z)?;
    let o = Options {
        rule: p.rule(S::HOST)?,
        momentum: p.text("momentum")? == "nesterov",
        restart: p.text("restart")? == "gradient" || from == Source::PowerIteration,
    };
    let mut f = Fista::start(s, 2 * n, o, &b, step, &z)?;
    f.advance(s, o.rule.max_iter, (&mut a, &mut r), &b, step)?;
    s.copy(&f.x, &mut z)?;
    rec.gate(s, &f.gate)?;
    a.h.sum(s, &z, (&mut a.g, &mut out[0]))?;
    a.h.take(s, LOW, &z, &mut out[1])?;
    a.h.take(s, SPARSE_HALF, &z, &mut out[2])?;
    rec.objective(s, &mut a, (&z, y), Some(&mut r))
}
