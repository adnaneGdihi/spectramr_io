//! The lesion states: ratios to the normal tissue, and the other lesion constants.

use super::body::{BODY_STATES, N_BODY_STATE};
use super::chest_disease::{CHEST_STATES, N_CHEST_STATE};
use super::late::{LATE_STATES, N_LATE_STATE};
use super::organs::{N_ORGAN_STATE, ORGAN_STATES};
use super::structure::{N_STRUCTURE_STATE, STRUCTURE_STATES};
use super::tissue::{CARTILAGE, FLUID, V, WHITE, a, d, s};
use super::torso::tissues::{N_TORSO_STATE, TORSO_STATES};
use super::vascular::{N_VASCULAR_STATE, VASCULAR_STATES};

/// A lesion state: ratios to the normal tissue of the same study, applied to `host` (the tissue
/// underneath when `None`).
#[derive(Clone, Copy)]
pub struct State {
    pub name: &'static str,
    pub label: u8,
    pub host: Option<u8>,
    /// T1, T2 (lowest, highest of the drawn range), PD, ADC.
    pub t1: [V; 2],
    pub t2: [V; 2],
    pub pd: V,
    pub adc: V,
}

const fn one(v: V) -> [V; 2] {
    [v, v]
}

const fn st(
    name: &'static str,
    label: u8,
    host: Option<u8>,
    t1: [V; 2],
    t2: [V; 2],
    pd: V,
    adc: V,
) -> State {
    State {
        name,
        label,
        host,
        t1,
        t2,
        pd,
        adc,
    }
}

pub const HEALTHY: u8 = 0;
pub const MS: u8 = 1;
pub const ACUTE: u8 = 2;
pub const SUBACUTE: u8 = 3;
pub const CHRONIC: u8 = 4;
pub const RIM: u8 = 5;
pub const CORE: u8 = 6;
pub const OEDEMA: u8 = 7;
pub const DEGENERATE: u8 = 8;
pub const LOST: u8 = 9;
/// The states of the brain and the knee, whose draws come first.
pub const N_FIRST_STATE: usize = 10;
pub(super) const N_BEFORE_VASCULAR: usize =
    N_FIRST_STATE + N_BODY_STATE + N_STRUCTURE_STATE + N_ORGAN_STATE;
pub(super) const N_STATE_BEFORE_TORSO: usize = N_BEFORE_VASCULAR + N_VASCULAR_STATE;
pub(super) const N_BEFORE_CHEST: usize = N_STATE_BEFORE_TORSO + N_TORSO_STATE;
pub(super) const N_BEFORE_LATE: usize = N_BEFORE_CHEST + N_CHEST_STATE;
pub const N_STATE: usize = N_BEFORE_LATE + N_LATE_STATE;

const UNIT: V = a(1.0);
const PIRKL: &str = "Pirkl 2021";
const DURAND: &str = "Durand-Munoz 2019";
const SRIV: &str = "Srivastava 2008";
const HAGI: &str = "Hagiwara 2017";

/// The rows of `super::body`, `super::structure`, `super::organs`, `super::vascular` and `super::chest_disease` follow, so an index never changes.
pub static STATES: [State; N_STATE] = {
    let mut all = [FIRST[0]; N_STATE];
    let mut i = 0;
    while i < N_STATE {
        all[i] = if i < N_FIRST_STATE {
            FIRST[i]
        } else if i < N_FIRST_STATE + N_BODY_STATE {
            BODY_STATES[i - N_FIRST_STATE]
        } else if i < N_FIRST_STATE + N_BODY_STATE + N_STRUCTURE_STATE {
            STRUCTURE_STATES[i - N_FIRST_STATE - N_BODY_STATE]
        } else if i < N_BEFORE_VASCULAR {
            ORGAN_STATES[i - N_FIRST_STATE - N_BODY_STATE - N_STRUCTURE_STATE]
        } else if i >= N_BEFORE_LATE {
            LATE_STATES[i - N_BEFORE_LATE]
        } else if i >= N_BEFORE_CHEST {
            CHEST_STATES[i - N_BEFORE_CHEST]
        } else if i >= N_STATE_BEFORE_TORSO {
            TORSO_STATES[i - N_STATE_BEFORE_TORSO]
        } else {
            VASCULAR_STATES[i - N_BEFORE_VASCULAR]
        };
        i += 1;
    }
    all
};

const FIRST: [State; N_FIRST_STATE] = [
    st("healthy", 0, None, one(UNIT), one(UNIT), UNIT, UNIT),
    st(
        "ms_lesion",
        9,
        Some(WHITE),
        one(d(1.54, HAGI)),
        one(d(1.27, HAGI)),
        d(1.23, HAGI),
        d(1.65, "John 2024"),
    ),
    // Acute T2 is `host + acute_slope * hours`, not a ratio.
    st(
        "stroke_acute",
        10,
        None,
        one(UNIT),
        one(UNIT),
        UNIT,
        s(0.58, "Schlaug 1997"),
    ),
    st(
        "stroke_subacute",
        10,
        None,
        one(a(1.15)),
        [d(1.4, SRIV), d(1.7, SRIV)],
        a(1.05),
        s(1.0, "Lansberg 2001"),
    ),
    st(
        "stroke_chronic",
        10,
        None,
        one(a(1.3)),
        one(d(1.9, SRIV)),
        a(1.1),
        s(1.48, SRIV),
    ),
    st(
        "tumour_rim",
        11,
        Some(WHITE),
        one(d(1.87, PIRKL)),
        one(d(2.4, PIRKL)),
        a(1.1),
        d(1.71, DURAND),
    ),
    st(
        "tumour_core",
        12,
        Some(WHITE),
        one(d(2.4, PIRKL)),
        one(d(6.5, PIRKL)),
        a(1.2),
        d(3.2, DURAND),
    ),
    st(
        "oedema",
        13,
        Some(WHITE),
        one(d(1.52, PIRKL)),
        one(d(2.0, PIRKL)),
        a(1.1),
        d(1.9, DURAND),
    ),
    st(
        "cartilage_degenerated",
        19,
        Some(CARTILAGE),
        [d(1.16, "Mittal 2019"), d(1.24, "Mittal 2019")],
        one(d(1.33, "Koller 2020")),
        UNIT,
        UNIT,
    ),
    st(
        "cartilage_lost",
        19,
        Some(FLUID),
        one(UNIT),
        one(UNIT),
        UNIT,
        UNIT,
    ),
];

/// Change of 1/T1 (per second) of an enhancing rim after contrast agent.
pub const AGENT_R1: V = a(1.5);
/// Coefficient of variation of a patient's tissue values.
pub const CV: V = a(0.04);
