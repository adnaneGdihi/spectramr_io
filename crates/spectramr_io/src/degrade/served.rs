//! What a caller may ask of each degradation: per `(source, axis)` and acquisition mode, its
//! options, its named inputs and what the image itself must be. Every row is read from the tables
//! that run the call (`table`, `volume`), so an axis ported there appears here unasked.

use super::super::core::error::{Error, Result};
use super::chain_check::{REQUIRES, Requirement};
use super::table::{self, Source};
use super::twin_kwargs;
use super::volume::described::described;
use super::volume::geometry::Mode;

/// How the slices of an image were acquired: each on its own, or as one volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acq {
    Slice,
    Volume(Mode),
}

impl Acq {
    pub const ALL: [Acq; 3] = [
        Acq::Slice,
        Acq::Volume(Mode::Multislice2d),
        Acq::Volume(Mode::Volume3d),
    ];

    pub fn name(self) -> &'static str {
        match self {
            Acq::Slice => "slice",
            Acq::Volume(m) => m.name(),
        }
    }

    pub fn parse(name: &str) -> Result<Acq> {
        let legal = Self::ALL.map(Acq::name);
        Self::ALL
            .into_iter()
            .find(|a| a.name() == name)
            .ok_or_else(|| Error::Value(format!("mode must be one of {legal:?}, got {name:?}")))
    }
}

/// The fields of an acquisition geometry, as `degrade_volume_into` and `Degrade` take them.
pub const GEOMETRY_FIELDS: [&str; 7] = [
    "mode",
    "voxel_mm",
    "slice_thickness_mm",
    "slice_gap_mm",
    "slice_order",
    "line_order",
    "b0_axis",
];

/// The image must be complex.
pub const COMPLEX: &str = "complex";

/// What one `(source, axis)` takes in one mode.
#[derive(Clone, Debug, PartialEq)]
pub struct Served {
    pub options: Vec<&'static str>,
    pub inputs: Vec<&'static str>,
    /// `"multicoil"`, `"qmaps"` ([`Requirement::NAMES`]) or [`COMPLEX`].
    pub requires: Vec<&'static str>,
}

/// The row of `(source, name)` in `acq`; `None` when it is not served there.
pub fn served(source: Source, name: &str, acq: Acq) -> Option<Served> {
    let (options, inputs, multicoil) = match acq {
        Acq::Slice => {
            let op = table::lookup(source, name).ok()?;
            let options = match source {
                Source::Registry => op.names(),
                Source::Core => Vec::new(),
                Source::Twin => twin_kwargs::acting(),
            };
            (options, op.inputs, op.multicoil)
        }
        Acq::Volume(mode) => {
            let (options, inputs) = (source == Source::Registry)
                .then(|| described(name, mode))
                .flatten()?;
            let coils = REQUIRES.contains(&(name, Requirement::Multicoil));
            (options, inputs, coils)
        }
    };
    let mut requires = Vec::new();
    if source == Source::Registry {
        let maps = |r: &Requirement| *r != Requirement::Multicoil;
        let declared = REQUIRES.iter().filter(|(n, r)| *n == name && maps(r));
        requires.extend(declared.map(|(_, r)| r.name()));
        let phase_only = table::lookup(source, name).is_ok_and(|op| op.phase_only);
        requires.extend(phase_only.then_some(COMPLEX));
    }
    requires.extend(multicoil.then_some(Requirement::Multicoil.name()));
    Some(Served {
        options,
        inputs: inputs.to_vec(),
        requires,
    })
}

/// The modes that serve `(source, name)`.
pub fn modes(source: Source, name: &str) -> Vec<&'static str> {
    let has = |a: &Acq| served(source, name, *a).is_some();
    Acq::ALL.into_iter().filter(has).map(Acq::name).collect()
}
