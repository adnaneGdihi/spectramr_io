//! Tissue and lesion states of the finer structures of a joint. They follow every earlier row, and draw after
//! them, so a patient without these structures keeps its values. Every value here is an assumption.

use super::body::{N_BODY, N_BODY_STATE};
use super::states::State;
use super::tissue::*;

/// The first label of this file.
const LABEL: u8 = 37;
pub const LIGAMENT: u8 = (N_FIRST + N_BODY) as u8;
pub(super) const N_STRUCTURE: usize = 1;

pub(super) const STRUCTURE: [Tissue; N_STRUCTURE] = [Tissue {
    name: "ligament",
    label: LABEL,
    v: [a(800.0), a(22.0), a(0.6), a(1.0), a(0.0)],
    low: None,
    acute_slope: a(0.0),
}];

pub const LIGAMENT_TORN: u8 = (N_FIRST_STATE + N_BODY_STATE) as u8;
pub const MENISCUS_TORN: u8 = LIGAMENT_TORN + 1;
pub(super) const N_STRUCTURE_STATE: usize = 2;

/// Both are filled with fluid, that of a ligament mixed with blood and torn fibres.
const fn torn(name: &'static str, label: u8, t1: [V; 2], t2: [V; 2], pd: V) -> State {
    State {
        name,
        label,
        host: Some(FLUID),
        t1,
        t2,
        pd,
        adc: a(0.8),
    }
}

pub(super) const STRUCTURE_STATES: [State; N_STRUCTURE_STATE] = [
    torn(
        "ligament_tear",
        LABEL + 1,
        [a(0.5), a(0.8)],
        [a(0.12), a(0.25)],
        a(0.95),
    ),
    torn("meniscus_tear", LABEL + 2, [a(1.0); 2], [a(1.0); 2], a(0.9)),
];
