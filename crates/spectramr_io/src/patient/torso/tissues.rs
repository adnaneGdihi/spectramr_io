//! The tissues and lesion states of the abdomen and the pelvis as volumes. They follow every earlier row and draw
//! after them, so an earlier patient keeps its values. A value without a source is an assumption.

use crate::patient::body::{LIVER, N_BODY, N_BODY_STATE, RENAL_CORTEX, TRANSITION, URINE};
use crate::patient::organs::{MYOMETRIUM, N_ORGAN, N_ORGAN_STATE, PANCREAS};
use crate::patient::parts::N_PART;
use crate::patient::states::{N_FIRST_STATE, State};
use crate::patient::structure::{N_STRUCTURE, N_STRUCTURE_STATE};
use crate::patient::tissue::*;
use crate::patient::vascular::N_VASCULAR_STATE;

const AT: u8 = (N_FIRST + N_BODY + N_STRUCTURE + N_ORGAN + N_PART) as u8;
pub const BILE: u8 = AT;
pub const ADRENAL: u8 = AT + 1;
pub const SEMINAL: u8 = AT + 2;
pub const ENDOMETRIUM: u8 = AT + 3;
pub const JUNCTIONAL: u8 = AT + 4;
pub const CERVIX: u8 = AT + 5;
pub const OVARY: u8 = AT + 6;
pub const N_TORSO: usize = 7;

/// The label of the first of these tissues; [`NAMES`] are the names from there on.
const LABEL: u8 = N_FIRST_LABEL as u8;
const LESION: u8 = LABEL + N_TORSO as u8;

pub const N_NAME: usize = 21;
pub const NAMES: [&str; N_NAME] = [
    "bile",
    "adrenal",
    "seminal_vesicle",
    "endometrium",
    "junctional_zone",
    "cervix",
    "ovary",
    "renal_cyst",
    "renal_cancer",
    "hydronephrosis",
    "cirrhotic_liver",
    "ascites",
    "gallstone",
    "pancreatic_cancer",
    "dilated_duct",
    "liver_metastasis",
    "haemangioma",
    "prostate_hyperplasia",
    "fibroid",
    "ovarian_cyst",
    "endometrial_cancer",
];

const BAZ: &str = "de Bazelaire 2004";
const ZHAO: &str = "10.4274/dir.2021.21884, medians, 3 T";

const fn row(name: &'static str, label: u8, t1: V, t2: V, pd: f64, adc: f64) -> Tissue {
    Tissue {
        name,
        label: LABEL + label,
        v: [t1, t2, a(pd), a(adc), a(0.0)],
        low: None,
        acute_slope: a(0.0),
    }
}

pub const TORSO: [Tissue; N_TORSO] = [
    row("bile", 0, a(2400.0), a(500.0), 0.98, 2.8),
    row("adrenal", 1, a(1000.0), a(65.0), 0.85, 1.2),
    row("seminal_vesicle", 2, a(1900.0), a(160.0), 0.92, 1.7),
    row("endometrium", 3, s(1453.0, BAZ), s(197.5, ZHAO), 0.92, 1.4),
    row("junctional_zone", 4, a(1250.0), a(45.0), 0.8, 1.1),
    row("cervix", 5, s(1616.0, BAZ), s(83.0, BAZ), 0.85, 1.6),
    row("ovary", 6, a(1500.0), a(95.0), 0.88, 1.4),
];

const STATE: u8 =
    (N_FIRST_STATE + N_BODY_STATE + N_STRUCTURE_STATE + N_ORGAN_STATE + N_VASCULAR_STATE) as u8;
pub const RENAL_CYST: u8 = STATE;
pub const RENAL_CANCER: u8 = STATE + 1;
pub const RENAL_NECROSIS: u8 = STATE + 2;
pub const HYDRONEPHROSIS: u8 = STATE + 3;
pub const CIRRHOTIC: u8 = STATE + 4;
pub const REGENERATIVE: u8 = STATE + 5;
pub const ASCITES: u8 = STATE + 6;
pub const GALLSTONE: u8 = STATE + 7;
pub const PANCREATIC_CANCER: u8 = STATE + 8;
pub const DILATED_DUCT: u8 = STATE + 9;
pub const METASTASIS: u8 = STATE + 10;
pub const HAEMANGIOMA: u8 = STATE + 11;
pub const GLANDULAR_NODULE: u8 = STATE + 12;
pub const STROMAL_NODULE: u8 = STATE + 13;
pub const FIBROID: u8 = STATE + 14;
pub const OVARIAN_CYST: u8 = STATE + 15;
pub const ENDOMETRIAL_CANCER: u8 = STATE + 16;
pub const N_TORSO_STATE: usize = 17;

const ADAMS: &str = "10.1186/s40644-019-0222-8, ISUP 4 and 2, 1.5 T";
const WANG: &str = "10.3389/fphys.2020.00008, 3 T";
const CHEN: &str = "10.1148/radiol.2016152037, metastases";
const YOSHI: &str = "10.1016/j.ejro.2020.100312, over the T1 of a liver here";
const FLL: &str = "10.1186/s12880-022-00873-8, over the ADC of a liver here";
const GROWTH: &str = "10.21037/qims-23-1663, over the myometrium here, 3 T";

const fn state(
    name: &'static str,
    label: u8,
    host: u8,
    t1: [V; 2],
    t2: [V; 2],
    more: [V; 2],
) -> State {
    State {
        name,
        label: LESION + label,
        host: Some(host),
        t1,
        t2,
        pd: more[0],
        adc: more[1],
    }
}

const ONE: V = a(1.0);

/// Ratios of T1, T2, PD and ADC to the tissue `host`.
pub const TORSO_STATES: [State; N_TORSO_STATE] = [
    state(
        "renal_cyst",
        0,
        URINE,
        [a(0.8), a(0.95)],
        [a(0.5), a(0.8)],
        [ONE, a(0.9)],
    ),
    state(
        "renal_cancer",
        1,
        RENAL_CORTEX,
        [a(1.2), a(1.45)],
        [d(1.04, ADAMS), d(1.39, ADAMS)],
        [a(1.05), a(0.85)],
    ),
    state(
        "renal_cancer_necrosis",
        1,
        FLUID,
        [a(0.75), a(0.9)],
        [a(0.25), a(0.4)],
        [a(0.95), a(0.75)],
    ),
    state("hydronephrosis", 2, URINE, [ONE; 2], [ONE; 2], [ONE, ONE]),
    state(
        "cirrhotic_liver",
        3,
        LIVER,
        [a(1.15), a(1.4)],
        [a(1.15), a(1.35)],
        [ONE, a(0.85)],
    ),
    state(
        "cirrhotic_nodule",
        3,
        LIVER,
        [a(0.9), a(1.0)],
        [a(0.8), a(0.92)],
        [ONE, a(0.85)],
    ),
    state(
        "ascites",
        4,
        FLUID,
        [a(1.1), a(1.3)],
        [a(0.9), a(1.3)],
        [ONE, ONE],
    ),
    state(
        "gallstone",
        5,
        BILE,
        [a(0.2), a(0.3)],
        [a(0.02), a(0.03)],
        [a(0.25), a(0.3)],
    ),
    state(
        "pancreatic_cancer",
        6,
        PANCREAS,
        [d(2.11, WANG); 2],
        [d(1.35, WANG); 2],
        [ONE, d(1.35, WANG)],
    ),
    state("dilated_duct", 7, BILE, [ONE; 2], [ONE; 2], [ONE, ONE]),
    state(
        "liver_metastasis",
        8,
        LIVER,
        [d(1.99, CHEN); 2],
        [d(1.54, CHEN); 2],
        [a(1.05), a(0.95)],
    ),
    state(
        "haemangioma",
        9,
        LIVER,
        [d(3.12, YOSHI); 2],
        [a(3.5), a(4.5)],
        [a(1.1), d(1.37, FLL)],
    ),
    state(
        "prostate_hyperplasia_glandular",
        10,
        TRANSITION,
        [a(1.05), a(1.2)],
        [a(1.4), a(1.8)],
        [a(1.05), a(1.25)],
    ),
    state(
        "prostate_hyperplasia_stromal",
        10,
        TRANSITION,
        [a(0.85), a(0.95)],
        [a(0.6), a(0.75)],
        [a(0.95), a(0.8)],
    ),
    state(
        "fibroid",
        11,
        MYOMETRIUM,
        [a(0.8), a(0.95)],
        [d(0.75, GROWTH); 2],
        [a(0.95), d(0.63, GROWTH)],
    ),
    state(
        "ovarian_cyst",
        12,
        FLUID,
        [a(0.95), a(1.2)],
        [a(0.8), a(1.2)],
        [ONE, a(0.95)],
    ),
    state(
        "endometrial_cancer",
        13,
        ENDOMETRIUM,
        [a(0.95), a(1.05)],
        [d(0.52, ZHAO); 2],
        [a(0.98), a(0.6)],
    ),
];
