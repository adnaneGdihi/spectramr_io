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
use crate::core::error::{Error, Result};

pub use super::meta_inputs::*;

/// A closed set of names.
macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($(#[$vdoc:meta])* $v:ident = $s:literal),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$vdoc])* $v),* }

        impl $name {
            /// Every name, in the order of the variants.
            pub const NAMES: &'static [&'static str] = &[$($s),*];

            pub fn name(self) -> &'static str {
                match self { $($name::$v => $s),* }
            }
        }
    };
}
pub(super) use named;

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
    PixelFit = "pixelwise_fit",
    Dictionary = "dictionary_matching",
    ModelBased = "model_based",
    Field = "field",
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
        /// A regular lattice of lines or points outside a fully sampled calibration block. A method
        /// that takes its calibration as an array needs the block only without one.
        LatticeWithCalibration = "lattice_with_calibration",
    }
);
named!(
    /// Whether the map-set axis may be longer than 1.
    Axis {
        One = "must_be_one",
        Independent = "independent",
    }
);
named!(
    /// An input every method reads the same way; anything else is an [`ArraySpec`] of its row.
    Input {
        Mask = "mask",
        /// Required as soon as the data has more than one coil.
        Maps = "maps",
        Weights = "weights",
        ReferenceImage = "x_ref",
        InitialImage = "x_init",
        /// `A^H y` in place of k-space ([`Given`](super::space::Given)). A row that does not list
        /// it needs k-space and refuses it.
        Adjoint = "adjoint",
    }
);
named!(
    /// The MR regimes, by gan_mri's names (`config/schemas/enums.py::Regime`).
    Workflow {
        Structural = "mri_structural",
        Quantitative = "mri_quantitative",
        Fingerprinting = "mri_fingerprinting",
        Functional = "mri_functional",
        DiffusionWeighted = "mri_diffusion_weighted",
        Perfusion = "mri_perfusion",
        Spectroscopic = "mri_spectroscopy",
        Flow = "mri_flow",
        Dynamic = "mri_dynamic",
    }
);
/// The regimes gan_mri's profiles give a reconstruction: a method that takes one image at a time
/// serves each of them. Spectroscopy has parameter mapping only.
pub const RECONSTRUCTED: &[Workflow] = &[
    Workflow::Structural,
    Workflow::Quantitative,
    Workflow::Fingerprinting,
    Workflow::Functional,
    Workflow::DiffusionWeighted,
    Workflow::Perfusion,
    Workflow::Flow,
    Workflow::Dynamic,
];
named!(
    /// What the result is, by gan_mri's names (`Task`).
    Task {
        Reconstruction = "reconstruction",
        ParameterMapping = "parameter_mapping",
    }
);

/// One dim, or a group of dims, of an output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    /// Every coupled axis in order.
    Coupled,
    Sets,
    Coils,
    /// The coils and their virtual conjugates.
    VirtualCoils,
    /// `h, w`.
    Plane,
    /// The value of an integer parameter.
    Count(&'static str),
    /// A dim of one of the call's arrays.
    Of(&'static str, usize),
    Fixed(usize),
    /// The output exists only when this flag is set; adds no dim.
    When(&'static str),
}

/// One array of the result, after the independent leading dims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputSpec {
    pub name: &'static str,
    /// Delivered as float32, the real part of the vector the method fills.
    pub real: bool,
    /// `ms`, `Hz`, `mm^2/s`, ...; `as_input` for the unit of the data.
    pub unit: &'static str,
    pub dims: &'static [Dim],
}

/// The combined image, one per map set.
pub const IMAGE: OutputSpec = OutputSpec {
    name: "image",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coupled, Dim::Sets, Dim::Plane],
};

named!(
    /// What the method reads of the phase of its data. Magnitudes give wrong values, valid ones
    /// among them, wherever it is not `none`.
    PhaseNeed {
        /// Magnitudes will do.
        None = "none",
        /// Real values with their sign, or complex ones.
        Sign = "sign",
        Complex = "complex",
        /// That of the dictionary or design it is compared with.
        AsModel = "as_model",
        /// Left to the row: a solver that keeps it does not compile.
        Unstated = "unstated",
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
    pub workflows: &'static [Workflow],
    pub task: Task,
    /// gan_mri's key of the signal model it inverts, whose parameters, signs and units it keeps.
    pub signal_model: Option<&'static str>,
    pub needs_phase: PhaseNeed,
    /// The parameter and its value under which magnitudes will do after all.
    pub magnitude_when: Option<(&'static str, &'static str)>,
    /// Whether every pixel is solved on its own.
    pub voxelwise: bool,
    /// Whether an item with an empty mask ends as `no_signal` with zero outputs instead of being
    /// refused: for a method whose items are planes and whose mask only says where the result
    /// is wanted, not which data it is fitted to.
    pub blank_items: bool,
    /// The names of the axes solved together, outermost first: echo, flip angle, frame, b-value,
    /// velocity encoding, ... They are the last leading dims of the data; all others are separate
    /// problems. Mask, weights and maps may each be shared over them or not.
    pub coupled: &'static [&'static str],
    pub map_sets: Axis,
    pub required: &'static [Input],
    pub optional: &'static [Input],
    pub arrays: &'static [ArraySpec],
    /// What it returns, in the order [`run`](super::methods::run) fills it.
    pub outputs: &'static [OutputSpec],
    pub quality: &'static [QualityReq],
    /// Whether `y -> x` is linear for fixed absolute parameters.
    pub linear: bool,
    pub convergence: Convergence,
    /// Whether every prox step is exact.
    pub exact_prox: bool,
    /// Whether it draws from a seeded stream; `seed` is then a parameter.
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

    pub const fn states_its_phase(&self) -> bool {
        !matches!(self.needs_phase, PhaseNeed::Unstated)
    }

    /// The outputs a call with `p` returns.
    pub fn listed<'a>(&'a self, p: &'a Params) -> impl Iterator<Item = &'static OutputSpec> + 'a {
        self.outputs.iter().filter(|o| {
            (o.dims.iter()).all(|d| !matches!(d, Dim::When(flag) if !p.flag(flag).unwrap_or(false)))
        })
    }

    /// The dims of one item of each output.
    pub fn output_dims(&self, s: &Shape, p: &Params) -> Result<Vec<Vec<usize>>> {
        let one = |d: &Dim| {
            Ok(match *d {
                Dim::Coupled => s.axes.clone(),
                Dim::Sets => vec![s.coils.sets],
                Dim::Coils => vec![s.coils.coils],
                Dim::VirtualCoils => vec![2 * s.coils.coils],
                Dim::Plane => vec![s.coils.grid.h, s.coils.grid.w],
                Dim::Fixed(n) => vec![n],
                Dim::When(_) => vec![],
                Dim::Count(name) => vec![p.count(name)?],
                Dim::Of(name, k) => vec![
                    s.array(name)
                        .and_then(|a| a.get(k + usize::from(self.per_item(name))))
                        .copied()
                        .ok_or_else(|| {
                            Error::Value(format!("{}: no dim {k} of {name}", self.name))
                        })?,
                ],
            })
        };
        self.listed(p)
            .map(|o| {
                let dims: Result<Vec<_>> = o.dims.iter().map(one).collect();
                Ok(dims?.concat())
            })
            .collect()
    }

    fn per_item(&self, array: &str) -> bool {
        self.arrays.iter().any(|a| a.name == array && a.per_item)
    }

    pub fn specs(&self) -> impl Iterator<Item = &'static ParamSpec> {
        self.params.iter().flat_map(|g| g.iter())
    }

    pub fn takes(&self, i: Input) -> bool {
        self.required.contains(&i) || self.optional.contains(&i)
    }
}
