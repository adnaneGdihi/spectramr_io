//! The precision plan of `data/precision.py` and the float16 pair encoding of
//! `data/collation/device_lift.py`, byte for byte (goldens from both owners).
//!
//! HELD precision (`mode`): single f32/c64, double f64/c128, half f16 with complex kept c64, header
//! as stored. COMPUTE precision: the declared training precision, else f64 for double and f32
//! otherwise. Integers are never cast by the plan; `as_float` names their float. Under half, complex
//! is held as a float16 pair (`(C, *S)` -> `(2C, *S)`, real plane then imaginary plane per
//! channel) and named in the item's [`PAIR_MARKER`]; the device stage rebuilds it at compute.
//! Every cast is torch's (`half.rs`): float64 -> float16 goes through float32.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};

/// Written on every item under half: the comma-joined keys held as float16 pairs.
pub const PAIR_MARKER: &str = "held_complex_pairs";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Single,
    Double,
    Half,
    Header,
}

impl Mode {
    const NAMES: Names<Mode> = Names::pairs(
        &[
            ("single", Mode::Single),
            ("double", Mode::Double),
            ("half", Mode::Half),
            ("header", Mode::Header),
        ],
        "data.precision.mode={name:?}; allowed: {legal}",
        List::Brackets,
    );

    pub fn parse(s: &str) -> Result<Mode> {
        Ok(Self::NAMES.parse(s)?)
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Single => "single",
            Mode::Double => "double",
            Mode::Half => "half",
            Mode::Header => "header",
        }
    }

    fn real(self) -> Option<DType> {
        match self {
            Mode::Single => Some(DType::F32),
            Mode::Double => Some(DType::F64),
            Mode::Half => Some(DType::F16),
            Mode::Header => None,
        }
    }

    fn complex(self) -> Option<DType> {
        match self {
            Mode::Double => Some(DType::C128),
            Mode::Header => None,
            _ => Some(DType::C64),
        }
    }
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F16 | DType::F32 | DType::F64)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrecisionPlan {
    pub mode: Mode,
    pub compute: DType,
    pub served_complex: Vec<String>,
    pub kspace_normalized: bool,
}

impl PrecisionPlan {
    /// The plan the option values `precision` and `compute` (a torch dtype name, or `None`) name:
    /// the one reading of those two options, for a source's `Options` and a stage's `Args` alike.
    pub fn named(precision: &str, compute: Option<&str>) -> Result<Self> {
        let mode = Mode::parse(precision)?;
        let compute = match compute {
            None => None,
            Some(n) => Some(DType::from_torch_name(n).ok_or_else(|| {
                Error::Value(format!("compute dtype {n:?} is not a torch dtype"))
            })?),
        };
        PrecisionPlan::new(mode, compute)
    }

    /// `compute = None` is data-only use: f64 for double, f32 otherwise.
    pub fn new(mode: Mode, compute: Option<DType>) -> Result<Self> {
        let compute = compute.unwrap_or(if mode == Mode::Double {
            DType::F64
        } else {
            DType::F32
        });
        if !matches!(compute, DType::F32 | DType::F64) {
            return Err(Error::Value(format!(
                "compute precision {}; allowed: [torch.float32, torch.float64]",
                compute.torch_name()
            )));
        }
        Ok(PrecisionPlan {
            mode,
            compute,
            served_complex: Vec::new(),
            kspace_normalized: false,
        })
    }

    pub fn compute_complex(&self) -> DType {
        if self.compute == DType::F64 {
            DType::C128
        } else {
            DType::C64
        }
    }

    pub fn compute_dtype(&self, d: DType) -> DType {
        if d.is_complex() {
            self.compute_complex()
        } else if is_float(d) {
            self.compute
        } else {
            d
        }
    }

    /// The dtype data stored as `d` is held in.
    pub fn target(&self, d: DType) -> DType {
        let held = if d.is_complex() {
            self.mode.complex()
        } else if is_float(d) {
            self.mode.real()
        } else {
            None
        };
        held.unwrap_or(d)
    }

    pub fn float_dtype(&self, stored: DType) -> DType {
        self.mode
            .real()
            .unwrap_or(if is_float(stored) { stored } else { DType::F32 })
    }

    /// The float `as_float` gives real data stored as `d`; complex refuses.
    pub fn as_float(&self, d: DType) -> Result<DType> {
        if d.is_complex() {
            return Err(Error::Type(format!(
                "as_float takes real data; got {} (use cast)",
                d.torch_name()
            )));
        }
        Ok(self.float_dtype(d))
    }

    pub fn complex_dtype(&self, stored_real: DType) -> DType {
        if self.float_dtype(stored_real) == DType::F64 {
            DType::C128
        } else {
            DType::C64
        }
    }

    pub fn coordinate_dtype(&self, stored: DType) -> DType {
        if self.float_dtype(stored) == DType::F64 {
            DType::F64
        } else {
            DType::F32
        }
    }

    pub fn casts_down_at_entry(&self) -> bool {
        self.mode == Mode::Double && self.compute == DType::F32
    }

    pub fn served(&self, stored: DType) -> DType {
        let want = self.target(stored);
        if self.casts_down_at_entry() {
            self.compute_dtype(want)
        } else {
            want
        }
    }

    pub fn check(&self, got: DType, stored: DType, place: &str) -> Result<()> {
        let want = self.served(stored);
        if got != want {
            return Err(Error::Type(format!(
                "{place}: data.precision.mode={} serves {} data as {}, but the tensor is {}; a \
                 step after the read changed its precision",
                super::pyrepr::string(self.mode.name()),
                stored.torch_name(),
                want.torch_name(),
                got.torch_name()
            )));
        }
        Ok(())
    }

    /// The owner's provenance stamp, key by key (`None` is Python's `None`).
    pub fn provenance(&self) -> Vec<(&'static str, Option<String>)> {
        let held = |d: Option<DType>| d.map_or("as stored".to_owned(), DType::torch_name);
        let half = self.mode == Mode::Half;
        vec![
            ("mode", Some(self.mode.name().to_owned())),
            ("real", Some(held(self.mode.real()))),
            ("complex", Some(held(self.mode.complex()))),
            ("compute_real", Some(self.compute.torch_name())),
            ("compute_complex", Some(self.compute_complex().torch_name())),
            (
                "chain_entry_cast",
                self.casts_down_at_entry()
                    .then(|| "float64->float32, once".to_owned()),
            ),
            (
                "complex_held_as",
                half.then(|| "float16 channel pair, rebuilt on the device".to_owned()),
            ),
        ]
    }
}

pub use super::cast::{
    FromFloat, ToFloat, cast_complex, cast_real, hold_as_pair, paired_keys, rebuild_from_pair,
};
