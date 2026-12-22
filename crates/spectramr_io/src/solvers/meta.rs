//! What a named method is: one [`SolverMeta`] per method, written in the method's own file under
//! `methods/` and listed by `methods/mod.rs`. It is the single owner of the method's name, domains,
//! layout, requirements, parameters and defaults: `check.rs` holds a call against it, the runner
//! reads the parameters it resolved, and Python shows it unchanged.
//!
//! A new enum value is appended here with the name it has in Python.

use super::check::Shape;
use super::params::{ParamSpec, Params};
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
named!(
    /// A property of the inputs a method needs for a good image, measured before the solve.
    Quality {
        /// The largest side lobe of the mask's point-spread function over its peak.
        Incoherence = "incoherence",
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

/// A quality requirement: the measured value may be at most `limit`. `check` reports a failure, and
/// a strict call raises on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualityReq {
    pub what: Quality,
    pub limit: f64,
}

pub struct SolverMeta {
    pub name: &'static str,
    pub doc: &'static str,
    pub citation: &'static str,
    pub family: Family,
    pub algorithm: &'static str,
    pub operator: &'static str,
    /// Each `(g, G)` of the objective's `sum g(G x)`.
    pub regularisers: &'static [&'static str],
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
    pub fn specs(&self) -> impl Iterator<Item = &'static ParamSpec> {
        self.params.iter().flat_map(|g| g.iter())
    }

    pub fn takes(&self, i: Input) -> bool {
        self.required.contains(&i) || self.optional.contains(&i)
    }
}
