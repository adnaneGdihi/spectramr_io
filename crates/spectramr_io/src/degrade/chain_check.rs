//! What a [`super::chain::DegradationChain`] refuses at construction: the owner's
//! `DegradationChain.__post_init__` (unknown, native-only, dual-bank axis; θ outside `[0, 1]`)
//! and `check_requirements`, run once against the inputs the caller declares it will have.

use super::super::core::error::Error;
use super::table::{self, Source};
use std::fmt;

/// An input a registry axis cannot run without (`spec.Requirement`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requirement {
    Multicoil,
    Qmaps,
    FatMap,
    VesselMap,
    TrajectoryRadial,
    SequenceEpi,
}

impl Requirement {
    pub const NAMES: [(&str, Requirement); 6] = [
        ("multicoil", Requirement::Multicoil),
        ("qmaps", Requirement::Qmaps),
        ("fat_map", Requirement::FatMap),
        ("vessel_map", Requirement::VesselMap),
        ("trajectory_radial", Requirement::TrajectoryRadial),
        ("sequence_epi", Requirement::SequenceEpi),
    ];

    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, r)| *r == self)
            .map_or("", |(n, _)| n)
    }
}

/// The axes whose owner declares a requirement (`spec.requires`); every other registry axis
/// declares none. `test_degrade_chain.py` compares this with the live registry.
pub const REQUIRES: &[(&str, Requirement)] = &[
    ("correlated_coil_noise", Requirement::Multicoil),
    ("coil_dropout", Requirement::Multicoil),
    ("pi_residual_aliasing", Requirement::Multicoil),
    ("imperfect_inversion", Requirement::Qmaps),
    ("field_contrast", Requirement::Qmaps),
];

/// The inputs the chain's caller will have: a requirement not listed is unmet.
#[derive(Clone, Debug, Default)]
pub struct Available(pub Vec<Requirement>);

/// Why a chain was refused, by the owner's error class.
#[derive(Debug)]
pub enum ChainError {
    /// `UnapplicableAxisError`.
    Unapplicable(String),
    /// `UnreplayableAxisError`.
    Unreplayable(String),
    /// `MissingInput`.
    Missing {
        axis: String,
        requirement: Requirement,
    },
    /// `ValueError` and the kernels' own errors.
    Other(Error),
}

impl fmt::Display for ChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unapplicable(m) | Self::Unreplayable(m) => f.write_str(m),
            Self::Missing { axis, requirement } => write!(
                f,
                "degradation '{axis}' requires input {} but none was given",
                requirement.name()
            ),
            Self::Other(e) => e.fmt(f),
        }
    }
}

impl From<Error> for ChainError {
    fn from(e: Error) -> Self {
        Self::Other(e)
    }
}

fn is_listed(source: Source, axis: &str) -> bool {
    table::names(source).contains(&axis)
}

/// The axes in both banks: the simulator filters them out of its registry loop, so a replay
/// would not reproduce the operator a fit scored.
pub fn dual_bank() -> Vec<&'static str> {
    let reg = table::names(Source::Registry);
    let mut v: Vec<&'static str> = table::names(Source::Twin)
        .into_iter()
        .filter(|n| reg.contains(n))
        .collect();
    v.sort_unstable();
    v
}

/// Every construction refusal of one link, in the owner's order.
pub fn check_link(axis: &str, theta: f64) -> Result<(), ChainError> {
    if !is_listed(Source::Registry, axis) {
        if is_listed(Source::Twin, axis) {
            return Err(ChainError::Unapplicable(format!(
                "'{axis}' is a native DigitalTwinSimulator axis, not a DEGRADATION_REGISTRY \
                 operator, so it cannot be applied standalone. Use the registry equivalent \
                 instead (e.g. 'rigid_motion' rather than 'motion')."
            )));
        }
        let mut known: Vec<&str> = table::names(Source::Registry);
        known.extend(table::names(Source::Twin));
        known.sort_unstable();
        known.dedup();
        return Err(ChainError::Unapplicable(format!(
            "'{axis}' is not a known degradation. Valid: {known:?}"
        )));
    }
    if dual_bank().contains(&axis) {
        return Err(ChainError::Unreplayable(format!(
            "'{axis}' is in BOTH the simulator's native bank and DEGRADATION_REGISTRY. The fit \
             would score the REGISTRY operator, but the simulator filters dual-bank names out of \
             its registry loop and defers to a native branch whose enable flag defaults False -- \
             so the axis contributes nothing on replay and the calibration would not reproduce. \
             Dual-bank axes: {:?}.",
            dual_bank()
        )));
    }
    if !(0.0..=1.0).contains(&theta) {
        return Err(Error::Value(format!(
            "theta for '{axis}' must lie in [0, 1]; got {theta}"
        ))
        .into());
    }
    super::check_name(Source::Registry, axis)?;
    Ok(())
}

/// The first declared requirement of `axis` the caller will not have.
pub fn check_requirements(axis: &str, have: &Available) -> Result<(), ChainError> {
    for (a, req) in REQUIRES.iter().filter(|(a, _)| *a == axis) {
        if !have.0.contains(req) {
            return Err(ChainError::Missing {
                axis: (*a).into(),
                requirement: *req,
            });
        }
    }
    Ok(())
}
