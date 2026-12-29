//! What the heart, the abdomen and the prostate share: their tissues, their lesion states and the
//! section of a trunk. A slice is axial: x to the patient's left, y anterior (negative) to
//! posterior, z inferior (negative) to superior. Every shape and size is an assumption.

use super::Phase;
use super::shape::{ANY, Con, Prim, Scene, mask};
use super::states::State;
use super::tissue::*;

pub const BLOOD: u8 = 15;
pub const MYOCARDIUM: u8 = 16;
pub const LUNG: u8 = 17;
pub const LIVER: u8 = 18;
pub const SPLEEN: u8 = 19;
pub const RENAL_CORTEX: u8 = 20;
pub const RENAL_MEDULLA: u8 = 21;
pub const GAS: u8 = 22;
pub const BOWEL: u8 = 23;
pub const PERIPHERAL: u8 = 24;
pub const TRANSITION: u8 = 25;
pub const URINE: u8 = 26;
pub(super) const N_BODY: usize = 12;

const BAZ: &str = "de Bazelaire 2004";
const STANISZ: &str = "Stanisz 2005, in vitro";
const PANDA: &str = "Panda 2019, fingerprinting";
const KALI: &str = "Kali 2014, canine";

const fn row(name: &'static str, label: u8, t1: V, t2: V, pd: f64, adc: V) -> Tissue {
    Tissue {
        name,
        label,
        v: [t1, t2, a(pd), adc, a(0.0)],
        low: None,
        acute_slope: a(0.0),
    }
}

pub(super) const BODY: [Tissue; N_BODY] = [
    row(
        "blood",
        20,
        s(1932.0, STANISZ),
        s(275.0, STANISZ),
        0.95,
        a(2.0),
    ),
    row(
        "myocardium",
        21,
        s(1230.0, KALI),
        s(46.0, KALI),
        0.85,
        a(1.5),
    ),
    row("lung", 22, a(1300.0), a(35.0), 0.2, a(2.0)),
    row("liver", 23, s(809.0, BAZ), s(34.0, BAZ), 0.8, a(1.2)),
    row("spleen", 24, a(1328.0), a(61.0), 0.85, a(0.8)),
    row(
        "renal_cortex",
        25,
        s(1142.0, BAZ),
        s(76.0, BAZ),
        0.85,
        a(1.9),
    ),
    row(
        "renal_medulla",
        26,
        s(1545.0, BAZ),
        s(81.0, BAZ),
        0.9,
        a(1.8),
    ),
    row("gas", 27, a(1.0), a(1.0), 0.0, a(0.0)),
    row("bowel", 28, a(1200.0), a(60.0), 0.8, a(1.5)),
    row(
        "prostate_peripheral",
        29,
        s(2240.0, PANDA),
        s(146.0, PANDA),
        0.9,
        s(1.68, PANDA),
    ),
    row("prostate_transition", 30, a(1700.0), a(85.0), 0.85, a(1.3)),
    row("urine", 31, a(4000.0), a(1000.0), 1.0, a(3.0)),
];

pub const INFARCT_ACUTE: u8 = 10;
pub const INFARCT_OEDEMA: u8 = 11;
pub const INFARCT_CHRONIC: u8 = 12;
pub const LIVER_LESION: u8 = 13;
pub const FATTY_LIVER: u8 = 14;
pub const PROSTATE_CANCER: u8 = 15;
pub(super) const N_BODY_STATE: usize = 6;

const fn state(name: &'static str, label: u8, t1: [V; 2], t2: [V; 2], pd: f64, adc: V) -> State {
    State {
        name,
        label,
        host: None,
        t1,
        t2,
        pd: a(pd),
        adc,
    }
}

pub(super) const BODY_STATES: [State; N_BODY_STATE] = [
    state(
        "infarct_acute",
        32,
        [d(1.27, KALI); 2],
        [d(1.39, KALI); 2],
        1.05,
        a(0.9),
    ),
    state(
        "infarct_oedema",
        33,
        [a(1.12); 2],
        [a(1.3); 2],
        1.05,
        a(1.1),
    ),
    state(
        "infarct_chronic",
        32,
        [d(1.18, KALI); 2],
        [d(1.05, KALI); 2],
        0.95,
        a(1.3),
    ),
    state(
        "liver_lesion",
        34,
        [a(1.4), a(1.9)],
        [a(1.7), a(2.4)],
        1.1,
        a(1.05),
    ),
    state("fatty_liver", 35, [a(1.0); 2], [a(1.0); 2], 1.0, a(0.9)),
    state(
        "prostate_cancer",
        36,
        [d(0.74, PANDA); 2],
        [d(0.38, PANDA); 2],
        0.95,
        d(0.42, PANDA),
    ),
];

/// Exponent of the field in T1: the ratio of 3 T to 1.5 T in the named source, or that of muscle.
pub(super) fn exponent(tissue: u8) -> (f64, Status, &'static str) {
    match tissue {
        LIVER | RENAL_CORTEX => (0.275, Status::Extrapolated, BAZ),
        SPLEEN | RENAL_MEDULLA => (0.275, Status::Assumption, ""),
        BLOOD => (0.423, Status::Extrapolated, STANISZ),
        GAS | URINE => (0.0, Status::Assumption, ""),
        _ => super::organs::exponent(tissue),
    }
}

/// Inside (`within`) or outside an ellipsoid of centre `c` and semi-axes `a`.
pub fn solid(c: [f64; 3], a: [f64; 3]) -> Con {
    Con::In { c, a, rot: 0.0 }
}

pub fn outside(c: [f64; 3], a: [f64; 3]) -> Con {
    Con::Out { c, a, rot: 0.0 }
}

pub fn ball(c: [f64; 3], r: f64) -> Con {
    solid(c, [r; 3])
}

/// Not in a ball.
pub fn beyond(c: [f64; 3], r: f64) -> Con {
    outside(c, [r; 3])
}

/// The part anterior to `y`, where gas collects in a patient lying on the back.
pub fn anterior(y: f64) -> Con {
    Con::Half {
        nx: 0.0,
        ny: 1.0,
        d: y,
    }
}

/// A section that does not change along z.
pub fn column(x: f64, y: f64, ax: f64, ay: f64) -> Con {
    solid([x, y, 0.0], [ax, ay, 1e6])
}

/// A lesion state over the tissues `over`.
pub fn mark(scene: &mut Scene, state: u8, over: &[u8], cons: Vec<Con>) {
    scene.push(Prim {
        tissue: None,
        state: Some(state),
        over: mask(over),
        cons,
    });
}

/// Bone with marrow inside `rim` mm of cortex.
pub fn bone(scene: &mut Scene, over: u64, at: [f64; 2], semi: [f64; 2], rim: f64) {
    let c = [at[0], at[1], 0.0];
    cased(scene, over, MARROW, c, [semi[0], semi[1], 1e6], rim, 0.0);
}

/// Bone turned by `rot` in plane, with `fill` inside `rim` mm of cortex.
pub fn cased(
    scene: &mut Scene,
    over: u64,
    fill: u8,
    c: [f64; 3],
    semi: [f64; 3],
    rim: f64,
    rot: f64,
) {
    scene.paint(BONE, over, vec![Con::In { c, a: semi, rot }]);
    // A column has no ends to case.
    let a = semi.map(|v| if v < 1e6 { v - rim } else { v });
    scene.paint(fill, mask(&[BONE]), vec![Con::In { c, a, rot }]);
}

/// The trunk: subcutaneous fat, a muscle wall and the cavity, filled with fat. The belly moves
/// `lift` mm forward, the back stays. Returns the cavity.
pub fn trunk(scene: &mut Scene, semi: [f64; 2], fat: f64, muscle: f64, lift: f64) -> Con {
    let shell = |d: f64| {
        let ay = semi[1] - d;
        column(0.0, -lift / 2.0, semi[0] - d, ay + lift / 2.0)
    };
    scene.paint(FAT, ANY, vec![shell(0.0)]);
    scene.paint(MUSCLE, mask(&[FAT]), vec![shell(fat)]);
    let cavity = shell(fat + muscle);
    scene.paint(FAT, mask(&[MUSCLE]), vec![cavity]);
    cavity
}

/// How far the diaphragm carries an organ, mm down and forward, at `phase`.
#[derive(Clone, Copy)]
pub struct Breath {
    /// Head-foot excursion of the liver, mm.
    pub amplitude: f64,
    pub state: f64,
}

impl Breath {
    pub fn new(amplitude: f64, phase: Phase) -> Self {
        Breath {
            amplitude,
            state: phase.breath,
        }
    }

    /// `c` moved by `share` of the liver's excursion towards the feet.
    pub fn carry(&self, c: [f64; 3], share: f64) -> [f64; 3] {
        [c[0], c[1], c[2] - share * self.amplitude * self.state]
    }

    /// Forward displacement of the belly.
    pub fn lift(&self) -> f64 {
        0.3 * self.amplitude * self.state
    }
}
