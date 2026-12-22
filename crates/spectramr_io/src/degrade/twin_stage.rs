//! The digital twin's stages (`twin.rs`): their names and the order `_native_stages` applies
//! them, shared by the `twin_native` chain and the planned call (`twin_plan.rs`).

use super::super::core::error::{Error, Result};

/// A stage of the twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Motion,
    B0Distortion,
    GradientNonlinearity,
    MagicAngle,
    B1,
    B0,
    Gibbs,
    ChemicalShift,
    EddyCurrent,
    SpikeNoise,
    RfZipper,
    Noise,
    Undersampling,
    RfCrosstalk,
}

impl Stage {
    /// The stages in the order `_native_stages` applies them.
    pub(crate) const ALL: [Stage; 14] = [
        Stage::Motion,
        Stage::B0Distortion,
        Stage::GradientNonlinearity,
        Stage::MagicAngle,
        Stage::B1,
        Stage::B0,
        Stage::Gibbs,
        Stage::ChemicalShift,
        Stage::EddyCurrent,
        Stage::SpikeNoise,
        Stage::RfZipper,
        Stage::Noise,
        Stage::Undersampling,
        Stage::RfCrosstalk,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Stage::Motion => "motion",
            Stage::B0Distortion => "b0_distortion",
            Stage::GradientNonlinearity => "gradient_nonlinearity",
            Stage::MagicAngle => "magic_angle",
            Stage::B1 => "b1",
            Stage::B0 => "b0",
            Stage::Gibbs => "gibbs",
            Stage::ChemicalShift => "chemical_shift",
            Stage::EddyCurrent => "eddy_current",
            Stage::SpikeNoise => "spike_noise",
            Stage::RfZipper => "rf_zipper",
            Stage::Noise => "noise",
            Stage::Undersampling => "undersampling",
            Stage::RfCrosstalk => "rf_crosstalk",
        }
    }

    /// The stage named `name`.
    pub(super) fn of(name: &str) -> Result<Stage> {
        Stage::ALL
            .into_iter()
            .find(|s| s.name() == name)
            .ok_or_else(|| {
                Error::Value(format!("the twin has no stage {name:?}; stages: {ORDER:?}"))
            })
    }
}

/// The stages' names in the order `_native_stages` applies them.
pub(super) const ORDER: [&str; 14] = {
    let mut out = [""; 14];
    let mut i = 0;
    while i < out.len() {
        out[i] = Stage::ALL[i].name();
        i += 1;
    }
    out
};

/// Validate `stages` (the axis first) and return them in the twin's order, noise always in.
pub(super) fn ordered(stages: &[&str]) -> Result<Vec<Stage>> {
    for (i, s) in stages.iter().enumerate() {
        Stage::of(s)?;
        if stages[..i].contains(s) {
            return Err(Error::Value(format!("stage {s:?} is given twice")));
        }
    }
    Ok(Stage::ALL
        .into_iter()
        .filter(|s| *s == Stage::Noise || stages.contains(&s.name()))
        .collect())
}
