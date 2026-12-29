//! The tissues and lesion states of the breast, the spine, the neck, the shoulder, the pancreas and
//! a pregnancy. They follow those of `super::structure`, so an earlier patient keeps its draws.

use super::body::{N_BODY, N_BODY_STATE};
use super::parts::FETAL_LUNG;
use super::states::{N_FIRST_STATE, State};
use super::structure::{N_STRUCTURE, N_STRUCTURE_STATE};
use super::tissue::*;
use super::torso::tissues::BILE;

const AT: u8 = (N_FIRST + N_BODY + N_STRUCTURE) as u8;
pub const FIBROGLANDULAR: u8 = AT;
pub const VERTEBRAL: u8 = AT + 1;
pub const NUCLEUS: u8 = AT + 2;
pub const ANNULUS: u8 = AT + 3;
pub const CORD_WHITE: u8 = AT + 4;
pub const CORD_GREY: u8 = AT + 5;
pub const THYROID: u8 = AT + 6;
pub const TENDON: u8 = AT + 7;
pub const PANCREAS: u8 = AT + 8;
pub const MYOMETRIUM: u8 = AT + 9;
pub const AMNIOTIC: u8 = AT + 10;
pub const PLACENTA: u8 = AT + 11;
pub const FETAL_WHITE: u8 = AT + 12;
pub const FETAL_GREY: u8 = AT + 13;
pub const FETAL_BODY: u8 = AT + 14;
pub(super) const N_ORGAN: usize = 15;

const STATE: u8 = (N_FIRST_STATE + N_BODY_STATE + N_STRUCTURE_STATE) as u8;
pub const BREAST_CANCER: u8 = STATE;
pub const DISC_EARLY: u8 = STATE + 1;
pub const DISC_ADVANCED: u8 = STATE + 2;
pub const HERNIATION: u8 = STATE + 3;
pub const CUFF_TEAR: u8 = STATE + 4;
pub(super) const N_ORGAN_STATE: usize = 5;

/// The label of the first of these tissues; `LABELS` lists their names from here on.
const LABEL: u8 = 40;

const BAZ: &str = "de Bazelaire 2004";
const CHEN: &str = "Chen 2019, fingerprinting";
const YANG: &str = "Yang 2022, medians by grade";
const SMITH: &str = "Smith 2008, cervical";
const LIU: &str = "Liu 2018, MOLLI";
const STOUT: &str = "Stout 2021, fingerprinting";
const GE: &str = "Ge 2026, 23 to 37 weeks";

const fn row(name: &'static str, label: u8, t1: V, t2: V, pd: f64, adc: f64) -> Tissue {
    Tissue {
        name,
        label: LABEL + label,
        v: [t1, t2, a(pd), a(adc), a(0.0)],
        low: None,
        acute_slope: a(0.0),
    }
}

/// T1, T2 at 3 T, PD and ADC.
pub(super) const ORGANS: [Tissue; N_ORGAN] = [
    row(
        "fibroglandular",
        0,
        s(1256.0, CHEN),
        s(46.0, CHEN),
        0.85,
        1.9,
    ),
    row("vertebral_marrow", 1, s(586.0, BAZ), s(49.0, BAZ), 0.8, 0.5),
    row("nucleus_pulposus", 2, a(1500.0), s(138.4, YANG), 0.95, 1.9),
    row("annulus_fibrosus", 3, a(900.0), a(45.0), 0.7, 1.2),
    row("cord_white", 4, s(876.0, SMITH), s(73.0, SMITH), 0.77, 0.9),
    row("cord_grey", 4, s(973.0, SMITH), s(76.0, SMITH), 0.86, 0.9),
    row("thyroid", 5, s(778.0, LIU), a(70.0), 0.85, 1.7),
    row("tendon", 6, a(700.0), a(20.0), 0.6, 0.8),
    row("pancreas", 7, s(725.0, BAZ), s(43.0, BAZ), 0.85, 1.6),
    row("myometrium", 8, s(1514.0, BAZ), s(79.0, BAZ), 0.85, 1.6),
    row("amniotic_fluid", 9, a(3500.0), a(1000.0), 1.0, 3.0),
    row("placenta", 10, s(1825.0, STOUT), s(60.0, STOUT), 0.9, 1.7),
    row("fetal_white_matter", 11, a(2400.0), s(215.2, GE), 0.95, 1.7),
    row("fetal_grey_matter", 12, a(2000.0), d(145.8, GE), 0.92, 1.3),
    row("fetal_body", 13, a(1500.0), a(90.0), 0.9, 1.5),
];

const fn state(name: &'static str, label: u8, host: u8, t1: V, t2: [V; 2], adc: f64) -> State {
    State {
        name,
        label: LABEL + 14 + label,
        host: Some(host),
        t1: [t1, t1],
        t2,
        pd: a(1.0),
        adc: a(adc),
    }
}

/// A disc by the T2 of its nucleus: grades II and III of Pfirrmann, then IV and V, over grade I.
pub(super) const ORGAN_STATES: [State; N_ORGAN_STATE] = [
    state(
        "breast_cancer",
        0,
        FIBROGLANDULAR,
        d(0.94, CHEN),
        [d(1.48, CHEN); 2],
        0.54,
    ),
    state(
        "disc_degenerated_early",
        1,
        NUCLEUS,
        a(0.9),
        [d(0.56, YANG), d(0.83, YANG)],
        0.85,
    ),
    state(
        "disc_degenerated_advanced",
        1,
        NUCLEUS,
        a(0.75),
        [d(0.37, YANG), d(0.38, YANG)],
        0.7,
    ),
    state(
        "disc_herniation",
        2,
        NUCLEUS,
        a(0.85),
        [a(0.45), a(0.8)],
        0.8,
    ),
    state("cuff_tear", 3, FLUID, a(1.0), [a(1.0); 2], 1.0),
];

/// Exponent of the field in T1, borrowed: that of fat for marrow, of white matter for the cord and the
/// fetal brain, none for fluid, of muscle for the rest.
pub(super) fn exponent(tissue: u8) -> (f64, Status, &'static str) {
    let n = match tissue {
        VERTEBRAL => 0.1743,
        CORD_WHITE | CORD_GREY | FETAL_WHITE | FETAL_GREY => 0.3477,
        AMNIOTIC | BILE => 0.0,
        FETAL_LUNG => 0.0,
        _ => 0.4203,
    };
    (n, Status::Assumption, "")
}
