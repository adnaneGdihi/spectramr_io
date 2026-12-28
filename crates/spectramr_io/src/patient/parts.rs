//! The tissues of the finer parts of a heart and of a fetus. They follow those of `super::organs` and draw after
//! them, so an earlier patient keeps its values. Those without a source are assumptions.

use super::body::N_BODY;
use super::organs::N_ORGAN;
use super::structure::N_STRUCTURE;
use super::tissue::*;

const AT: u8 = (N_FIRST + N_BODY + N_STRUCTURE + N_ORGAN) as u8;
pub const VALVE: u8 = AT;
pub const FETAL_LUNG: u8 = AT + 1;
pub const FETAL_LIVER: u8 = AT + 2;
pub const FETAL_KIDNEY: u8 = AT + 3;
pub(super) const N_PART: usize = 4;

/// The label of the first of these tissues.
const LABEL: u8 = 58;

const ADC: &str = "10.1038/s41598-024-73902-x, 20 to 38 weeks";

const fn row(name: &'static str, label: u8, t1: f64, t2: f64, pd: f64, adc: V) -> Tissue {
    Tissue {
        name,
        label: LABEL + label,
        v: [a(t1), a(t2), a(pd), adc, a(0.0)],
        low: None,
        acute_slope: a(0.0),
    }
}

/// A valve is the collagen of a tendon with more water; the lungs of a fetus are full of fluid.
pub(super) const PARTS: [Tissue; N_PART] = [
    row("heart_valve", 0, 1000.0, 30.0, 0.7, a(1.0)),
    row("fetal_lung", 1, 2500.0, 180.0, 0.95, s(1.92, ADC)),
    row("fetal_liver", 2, 1100.0, 60.0, 0.85, a(1.3)),
    row("fetal_kidney", 3, 1900.0, 130.0, 0.92, s(1.34, ADC)),
];
