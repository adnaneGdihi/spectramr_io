//! What a solve reports per item: [`STATS`] and how a method records them.

use crate::core::error::{Error, Result};
use crate::solvers::algo::power::{Source, norm2};
use crate::solvers::ops::Operator;
use crate::solvers::reg::Prox;
use crate::solvers::space::{Coef, Given, Op, Space, num, per};

macro_rules! stats {
    ($($(#[$doc:meta])* $v:ident = $s:literal),* $(,)?) => {
        /// One float64 per item that a solve reports; NaN where a method has none.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Stat { $($(#[$doc])* $v),* }

        /// The names of [`Stat`], in order.
        pub const STATS: &[&str] = &[$($s),*];
    };
}

stats! {
    /// `super::space::status`.
    Status = "status",
    Iterations = "iterations",
    /// The method's own test quantity at its last iteration.
    Residual = "residual",
    /// `||A x - y|| / ||y||` over the measured samples; NaN when only `A^H y` was given.
    DataResidual = "data_residual",
    Objective = "objective",
    /// `max |A^H y|`, what a relative weight of a 1-homogeneous penalty multiplies.
    DataScale = "data_scale",
    /// The penalty weight in the objective's own units.
    Lam = "lambda_absolute",
    /// The bound of `||A||^2`.
    Lipschitz = "lipschitz",
    /// How: 0 the closed bound, 1 from a power iteration, 2 given.
    From = "lipschitz_source",
    Step = "step",
    /// ADMM's penalty.
    Rho = "rho",
    /// The absolute weight of a second, sparse penalty; NaN where a method has one penalty.
    LamSparse = "lambda_sparse",
    /// The 95th percentile of the g-factor of fitted interpolation weights.
    GFactorP95 = "g_factor_p95",
    /// The share of unmeasured samples whose mirror is off the grid; NaN outside LORAKS.
    Unpartnered = "unpartnered_share",
    /// The share of a lifted matrix's energy beyond the kept singular values.
    TailEnergy = "tail_energy",
    /// Iterations in which the item took a full eigendecomposition.
    FullSteps = "full_eigh_steps",
    /// Iterations that tried the subspace of the previous one.
    SubspaceSteps = "subspace_steps",
    /// The absolute weight along the motion states; NaN where a method has none.
    LamMotion = "lambda_motion",
    /// The share of voxels a map method marks valid.
    ValidShare = "valid_share",
    /// The shortest and longest T1 of the branch a lookup can return, ms.
    T1BranchMin = "t1_branch_min",
    T1BranchMax = "t1_branch_max",
    /// The whole-sample k-space centre about which a method mirrored the item.
    MirrorRow = "mirror_centre_row",
    MirrorColumn = "mirror_centre_column",
}

/// A solve's [`STATS`], one set of scalars each.
pub struct Record<S: Space>(pub Vec<S::Scalars>);

impl<S: Space> Record<S> {
    pub(in crate::solvers) fn clear(&self, s: &S) -> Result<()> {
        (self.0.iter()).try_for_each(|v| s.map(Op::Add, num(f64::NAN), num(0.0), v))
    }

    pub fn at(&self, k: Stat) -> &S::Scalars {
        &self.0[k as usize]
    }

    pub fn put(&self, s: &S, k: Stat, v: Coef<S::Scalars>) -> Result<()> {
        s.map(Op::Add, v, num(0.0), self.at(k))
    }

    /// The bound of `||A||^2`, `given` or found, and how it was obtained. A `given` one below the
    /// operator's own is refused, which on CUDA waits for the device once, in setup; an item whose
    /// operator is 0 keeps the bound 0.
    pub fn norm2(&self, s: &S, a: &mut impl Operator<S>, given: Option<f64>) -> Result<Source> {
        let out = self.at(Stat::Lipschitz);
        let from = match given {
            Some(v) => {
                if a.bound(s, out)? {
                    let low = |b: &&f64| v < **b * (1.0 - 1e-6);
                    if let Some(b) = s.read(out)?.iter().flatten().find(low) {
                        return Err(Error::Value(format!(
                            "lipschitz = {v} is below the bound {b} of ||A||^2: the iteration \
                             would diverge"
                        )));
                    }
                    s.map(Op::Gate, num(v), per(out), out)?;
                } else {
                    s.map(Op::Add, num(v), num(0.0), out)?;
                }
                Source::Given
            }
            None => norm2(s, a, 0, out)?,
        };
        self.put(s, Stat::From, num(f64::from(from as u8)))?;
        Ok(from)
    }

    /// A direct method's record: converged, no iteration. The shared screen marks `no_signal`.
    pub fn done(&self, s: &S) -> Result<()> {
        let converged = crate::solvers::space::status::CONVERGED;
        self.put(s, Stat::Status, num(converged))?;
        self.put(s, Stat::Iterations, num(0.0))
    }

    /// NaN for `stats` of every item whose status is non-finite: it has nothing to report.
    pub fn unreported_where_nonfinite(&self, s: &S, stats: &[Stat]) -> Result<()> {
        let (nan, state) = (s.scalars(0.0)?, self.at(Stat::Status));
        s.map(
            Op::Sub,
            per(state),
            num(crate::solvers::space::status::NONFINITE),
            &nan,
        )?;
        s.map(Op::IsZero, per(&nan), num(0.0), &nan)?;
        s.map(Op::Gate, num(f64::NAN), per(&nan), &nan)?;
        stats
            .iter()
            .try_for_each(|&stat| s.map(Op::First, per(&nan), per(self.at(stat)), self.at(stat)))
    }

    /// How a gate ended: status, iterations and its relative test quantity.
    pub fn gate(&self, s: &S, g: &crate::solvers::algo::stop::Gate<S>) -> Result<()> {
        self.put(s, Stat::Status, per(&g.status))?;
        self.put(s, Stat::Iterations, per(&g.count))?;
        let r = self.at(Stat::Residual);
        s.map(Op::Div, per(&g.size2), per(&g.reference2), r)?;
        s.map(Op::Sqrt, per(r), num(0.0), r)
    }

    /// Records the share of voxels set in the `valid` plane of every item.
    pub fn valid_share(&self, s: &S, valid: &S::Vector, h_w: usize) -> Result<()> {
        let share = self.at(Stat::ValidShare);
        s.dot(valid, valid, share)?;
        s.map(Op::Div, per(share), num(h_w as f64), share)
    }

    /// Adds `k lam Re <u, v>` to the objective.
    pub fn quadratic(
        &self,
        s: &S,
        (k, lam): (f64, &S::Scalars),
        (u, v): (&S::Vector, &S::Vector),
    ) -> Result<()> {
        let (j, extra) = (self.at(Stat::Objective), s.scalars(0.0)?);
        s.dot(u, v, &extra)?;
        s.map(Op::Mul, per(&extra), Coef { k, s: Some(lam) }, &extra)?;
        s.map(Op::Add, per(j), per(&extra), j)
    }

    /// The data residual and the objective at `x`: one application of `A`. From `b = A^H y`
    /// there is no residual, and the objective is `1/2 ||A x||^2 - Re <x, b> + R(x)`, short of the
    /// constant `1/2 ||y||^2`.
    pub fn objective<'a>(
        &self,
        s: &S,
        a: &mut impl Operator<S>,
        (x, y): (&S::Vector, impl Into<Given<&'a S::Vector>>),
        penalty: Option<&mut dyn Prox<S>>,
    ) -> Result<()>
    where
        S::Vector: 'a,
    {
        let (r, j) = (self.at(Stat::DataResidual), self.at(Stat::Objective));
        let fit = s.scalars(0.0)?;
        match y.into() {
            Given::Kspace(y) => {
                // The right-hand side's own size, held in `j` for a moment.
                a.misfit(s, None, y, j)?;
                a.misfit(s, Some(x), y, r)?;
                s.map(Op::Mul, per(r), num(0.5), &fit)?;
                s.map(Op::Div, per(r), per(j), r)?;
                s.map(Op::Sqrt, per(r), num(0.0), r)?;
            }
            Given::Adjoint(b) => {
                let mut ax = s.vector(a.image_len())?;
                a.normal(s, x, &mut ax)?;
                s.dot(x, &ax, &fit)?;
                s.dot(x, b, j)?;
                s.map(Op::Mul, per(&fit), num(0.5), &fit)?;
                s.map(Op::Sub, per(&fit), per(j), &fit)?;
            }
        }
        s.map(Op::Add, num(0.0), num(0.0), j)?;
        if let Some(p) = penalty {
            p.value(s, x, j)?;
        }
        s.map(Op::Add, per(j), per(&fit), j)
    }
}
