//! What a named method is: one [`SolverMeta`] per method, written in the method's own file under
//! `methods/` and listed by `methods/mod.rs`. It is the single owner of the method's name, domains,
//! layout, requirements, parameters and defaults: `check.rs` holds a call against it, the runner
//! reads the parameters it resolved, and Python shows it unchanged.
//!
//! A new enum value is appended here with the name it has in Python.

use super::algo::Algorithm;
use super::check::Shape;
use super::params::{ParamSpec, Params};
use super::reg::Pair;
use super::space::Coils;
use crate::core::error::Result;

/// A closed set of names.
macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($(#[$vdoc:meta])* $v:ident = $s:literal),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$vdoc])* $v),* }

        impl $name {
            pub fn name(self) -> &'static str {
                match self { $($name::$v => $s),* }
            }
        }
    };
}

named!(Family {
    Direct = "direct",
    KspaceInterp = "kspace_interpolation",
    LinearLs = "linear_least_squares",
    Proximal = "proximal",
    PrimalDual = "primal_dual",
    Splitting = "splitting",
    Projection = "projection",
    StructuredLowRank = "structured_low_rank",
    Nonlinear = "nonlinear",
});
named!(
    /// Where a method's input, iterate or output lives.
    Domain {
        Kspace = "kspace",
        Image = "image",
        CoilImages = "coil_images",
        Lifted = "lifted",
        ImageAndCoils = "image_and_coils",
    }
);
named!(Trajectory {
    Cartesian = "cartesian",
    NonCartesian = "non_cartesian",
    Both = "both",
});
named!(
    /// The sampling a method is meant for.
    Sampling {
        Any = "any",
        Uniform = "uniform",
        Lattice = "lattice",
        Incoherent = "incoherent",
        PartialFourier = "partial_fourier",
        WithCalibration = "with_calibration",
    }
);
named!(
    /// How a named axis of the layout may be used: `Independent` slots are solved one by one,
    /// `Coupled` ones together.
    Axis {
        One = "must_be_one",
        Independent = "independent",
        Coupled = "coupled",
    }
);
named!(
    /// An input besides k-space.
    Input {
        Mask = "mask",
        /// Required as soon as the data has more than one coil.
        Maps = "maps",
        Weights = "weights",
        ReferenceImage = "x_ref",
        InitialImage = "x_init",
        Trajectory = "trajectory",
        AcsRegion = "acs",
        Kernel = "kernel",
        PeAxis = "pe_axis",
        Basis = "basis",
        PhaseEstimate = "phase",
        Rank = "rank",
        Seed = "seed",
        Denoiser = "denoiser",
    }
);
named!(Convergence {
    Direct = "direct",
    /// To the solution of a linear system, in finitely many exact steps.
    LinearSystem = "guaranteed_linear_system",
    /// To the minimum of a convex objective.
    Convex = "guaranteed_convex",
    Conditional = "conditional",
    None = "none",
});

/// The side of its limit on which a measured value is good.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    AtMost(f64),
    AtLeast(f64),
}

named!(
    /// What an unmet requirement does; a strict call raises on either.
    OnFail {
        Warn = "warn",
        Raise = "raise",
    }
);

/// A requirement measured on the mask before the solve, each plane alone and the worst one
/// reported. The measurement travels with the row, so a new one needs no edit of `check.rs`.
#[derive(Clone, Copy)]
pub struct QualityReq {
    pub name: &'static str,
    pub limit: Limit,
    pub on_fail: OnFail,
    pub measure: fn(&Look) -> f64,
}

/// What a measurement may read.
pub struct Look<'a> {
    /// One `(h, w)` plane of zeros and ones.
    pub mask: &'a [f32],
    pub plane: (usize, usize),
    pub coils: usize,
    pub params: &'a Params,
}

pub struct SolverMeta {
    pub name: &'static str,
    pub doc: &'static str,
    pub citation: &'static str,
    pub family: Family,
    pub algorithm: Algorithm,
    pub operator: &'static str,
    /// Each `(g, G)` of the objective's `sum g(G x)`. A row whose algorithm does not take one of
    /// them does not compile.
    pub regularisers: &'static [Pair],
    pub tier: u8,
    pub input_domain: Domain,
    pub solve_domain: Domain,
    pub output_domain: Domain,
    pub trajectory: Trajectory,
    pub sampling: Sampling,
    pub accel_limit: &'static str,
    /// The time, contrast or repetition axis, and the map-set axis.
    pub extra_axis: Axis,
    pub map_sets: Axis,
    pub required: &'static [Input],
    pub optional: &'static [Input],
    pub quality: &'static [QualityReq],
    /// Whether `y -> x` is linear for fixed absolute parameters.
    pub linear: bool,
    pub convergence: Convergence,
    /// Whether every prox step is exact.
    pub exact_prox: bool,
    /// Whether it draws from a seeded stream; it then requires [`Input::Seed`].
    pub draws: bool,
    /// Groups of parameters, so that methods share a group by naming it.
    pub params: &'static [&'static [ParamSpec]],
    /// The method's own refusals of a shape or a combination of parameters.
    pub refuse: fn(&Shape, &Params) -> Result<()>,
}

/// The [`SolverMeta::refuse`] of a method with nothing of its own to refuse.
pub fn nothing(_: &Shape, _: &Params) -> Result<()> {
    Ok(())
}

impl SolverMeta {
    /// Whether the algorithm takes every regulariser of the row.
    pub const fn composes(&self) -> bool {
        let mut k = 0;
        while k < self.regularisers.len() {
            if !self.algorithm.accepts(&self.regularisers[k]) {
                return false;
            }
            k += 1;
        }
        true
    }

    /// Elements of one item's result: its image, its coil data, or its images followed by one set
    /// of coil maps per image set and frame.
    pub fn output(&self, c: &Coils) -> usize {
        match self.output_domain {
            Domain::Image => c.image(),
            Domain::Kspace | Domain::CoilImages | Domain::Lifted => c.data(),
            Domain::ImageAndCoils => c.image() + c.sets * c.data(),
        }
    }

    pub fn specs(&self) -> impl Iterator<Item = &'static ParamSpec> {
        self.params.iter().flat_map(|g| g.iter())
    }

    pub fn takes(&self, i: Input) -> bool {
        self.required.contains(&i) || self.optional.contains(&i)
    }
}
