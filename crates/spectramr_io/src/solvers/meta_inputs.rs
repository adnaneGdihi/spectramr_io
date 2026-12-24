//! The parts of a [`SolverMeta`](super::meta::SolverMeta) about what a method is given: its own
//! arrays, and the requirements measured before a solve.

use super::meta::named;
use super::params::Params;
use super::space::C32;

/// One dim, or a group of dims, of an array of a method's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// Every coupled axis in order.
    Coupled,
    /// `h, w`.
    Plane,
    Fixed(usize),
    Any,
}

impl Extent {
    pub fn name(self) -> String {
        match self {
            Extent::Coupled => "coupled".into(),
            Extent::Plane => "plane".into(),
            Extent::Fixed(n) => n.to_string(),
            Extent::Any => "any".into(),
        }
    }
}

/// An array of a method's own: a dictionary, a basis, a trajectory, echo times, a field map, ...
/// Rows build it with [`ArraySpec::real`] or [`ArraySpec::complex`] and the methods after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArraySpec {
    pub name: &'static str,
    /// Float32, else complex64.
    pub real: bool,
    /// Dims after the leading ones of a per-item array.
    pub rank: usize,
    /// The unit its values are read in, "" for none.
    pub unit: &'static str,
    pub required: bool,
    /// Given per item, or once for all of them, behind the data's independent leading dims (a B1 or
    /// field map); else one array for the whole call.
    pub per_item: bool,
    /// The method reads its values in setup, so they also come with the parameters.
    pub on_host: bool,
    /// The `rank` dims, checked before the solve; empty where the method checks them itself.
    pub shape: &'static [Extent],
    pub doc: &'static str,
}

impl ArraySpec {
    /// A required complex64 array of `rank` dims, one for the whole call.
    pub const fn complex(name: &'static str, rank: usize, doc: &'static str) -> Self {
        ArraySpec {
            name,
            real: false,
            rank,
            unit: "",
            required: true,
            per_item: false,
            on_host: false,
            shape: &[],
            doc,
        }
    }

    /// The same in float32.
    pub const fn real(name: &'static str, rank: usize, doc: &'static str) -> Self {
        ArraySpec {
            real: true,
            ..Self::complex(name, rank, doc)
        }
    }

    pub const fn in_unit(self, unit: &'static str) -> Self {
        ArraySpec { unit, ..self }
    }

    pub const fn optional(self) -> Self {
        ArraySpec {
            required: false,
            ..self
        }
    }

    /// Its values shape the work. For real arrays of a few numbers: a device tensor is waited for.
    pub const fn on_host(self) -> Self {
        ArraySpec {
            on_host: true,
            ..self
        }
    }

    pub const fn per_item(self) -> Self {
        ArraySpec {
            per_item: true,
            ..self
        }
    }

    pub const fn shaped(self, shape: &'static [Extent]) -> Self {
        ArraySpec { shape, ..self }
    }

    /// The dims a call with these coupled axes and plane needs, `None` for any extent.
    pub fn wanted(&self, axes: &[usize], (h, w): (usize, usize)) -> Vec<Option<usize>> {
        let dims = |e: &Extent| match e {
            Extent::Coupled => axes.iter().copied().map(Some).collect(),
            Extent::Plane => vec![Some(h), Some(w)],
            Extent::Fixed(n) => vec![Some(*n)],
            Extent::Any => vec![None],
        };
        self.shape.iter().flat_map(dims).collect()
    }
}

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

/// A requirement measured before the solve, each item alone and the worst one reported. The
/// measurement travels with the row, so a new one needs no edit of `check.rs`.
#[derive(Clone, Copy)]
pub struct QualityReq {
    pub name: &'static str,
    pub limit: Limit,
    pub on_fail: OnFail,
    /// Whether it reads [`Look::maps`]; the caller brings them to the host only then.
    pub reads_maps: bool,
    /// NaN where it says nothing about the item.
    pub measure: fn(&Look) -> f64,
}

impl QualityReq {
    /// One that warns.
    pub const fn new(name: &'static str, limit: Limit, measure: fn(&Look) -> f64) -> Self {
        QualityReq {
            name,
            limit,
            on_fail: OnFail::Warn,
            reads_maps: false,
            measure,
        }
    }

    pub const fn raises(self) -> Self {
        QualityReq {
            on_fail: OnFail::Raise,
            ..self
        }
    }

    pub const fn with_maps(self) -> Self {
        QualityReq {
            reads_maps: true,
            ..self
        }
    }
}

/// What a measurement may read of one item.
pub struct Look<'a> {
    /// `(frames, h, w)`: 1 where a sample has weight, the mask times `weights > 0`. `frames` is 1
    /// when the coupled axes share the mask.
    pub mask: &'a [f32],
    pub frames: usize,
    pub plane: (usize, usize),
    /// `(frames, h, w)`, when weights were given.
    pub weights: Option<&'a [f32]>,
    pub coils: usize,
    /// Given to a requirement that reads them, when the call has maps.
    pub maps: Option<MapView<'a>>,
    /// The names and dims of the method's own arrays, those of a per-item one behind its items.
    pub arrays: &'a [(String, Vec<usize>)],
    pub params: &'a Params,
}

impl Look<'_> {
    pub fn array(&self, name: &str) -> Option<&[usize]> {
        (self.arrays.iter().find(|a| a.0 == name)).map(|a| &a.1[..])
    }
}

/// One item's maps `(frames, sets, coils, h, w)` on the host. For a line mask `plane` keeps every
/// line along the mask's axis and only some points along the lines.
#[derive(Clone, Copy)]
pub struct MapView<'a> {
    pub data: &'a [C32],
    pub frames: usize,
    pub sets: usize,
    pub plane: (usize, usize),
}
