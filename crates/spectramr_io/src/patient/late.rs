//! The tissues and lesion states of the later diseases and details of the head, the spine, the neck and the joints.
//! They follow every earlier row and draw after them, so an earlier patient keeps its values. `docs/patient-twin.md`
//! lists the sources; a value without one is an assumption.

use super::body::{N_BODY, SPLEEN};
use super::organs::{N_ORGAN, NUCLEUS, THYROID, VERTEBRAL};
use super::parts::N_PART;
use super::states::{N_BEFORE_LATE, RIM, State};
use super::structure::{LIGAMENT, N_STRUCTURE};
use super::tissue::*;

const AT: u8 = (N_FIRST + N_BODY + N_STRUCTURE + N_ORGAN + N_PART) as u8;
pub const DURA: u8 = AT;
pub const VITREOUS: u8 = AT + 1;
pub const LENS: u8 = AT + 2;
pub(super) const N_LATE: usize = 3;

/// The label of the first of these tissues; the states follow them.
const LABEL: u8 = 69;

/// The labels of this file in their order.
pub(super) const LATE_LABELS: [&str; 25] = [
    "dura",
    "vitreous",
    "lens",
    "meningioma",
    "abscess_rim",
    "abscess_core",
    "metastasis",
    "cavernoma",
    "cavernoma_rim",
    "hippocampal_sclerosis",
    "vertebral_fracture",
    "vertebral_metastasis",
    "modic_change",
    "canal_stenosis",
    "thyroid_nodule",
    "lymph_node",
    "cord_lesion",
    "necrotic_bone",
    "necrosis_rim",
    "marrow_oedema",
    "bone_cyst",
    "osteophyte",
    "cartilage_worn",
    "labral_tear",
    "effusion",
];

const fn tissue(name: &'static str, label: u8, v: [f64; 4]) -> Tissue {
    Tissue {
        name,
        label: LABEL + label,
        v: [a(v[0]), a(v[1]), a(v[2]), a(v[3]), a(0.0)],
        low: None,
        acute_slope: a(0.0),
    }
}

pub(super) const LATE: [Tissue; N_LATE] = [
    tissue("dura", 0, [900.0, 25.0, 0.6, 0.8]),
    tissue("vitreous", 1, [4000.0, 1000.0, 1.0, 2.9]),
    tissue("lens", 2, [1000.0, 25.0, 0.65, 0.8]),
];

const STATE: u8 = N_BEFORE_LATE as u8;
pub const MENINGIOMA: u8 = STATE;
pub const ABSCESS_RIM: u8 = STATE + 1;
pub const ABSCESS_CORE: u8 = STATE + 2;
pub const METASTASIS: u8 = STATE + 3;
pub const CAVERNOMA: u8 = STATE + 4;
pub const CAVERNOMA_RIM: u8 = STATE + 5;
pub const SCLEROSIS: u8 = STATE + 6;
pub const FRACTURE: u8 = STATE + 7;
pub const BONE_METASTASIS: u8 = STATE + 8;
/// The first of three types.
pub const MODIC: u8 = STATE + 9;
pub const STENOSIS: u8 = STATE + 12;
pub const NODULE: u8 = STATE + 13;
pub const NODULE_CYST: u8 = STATE + 14;
pub const NODE: u8 = STATE + 15;
pub const CORD_LESION: u8 = STATE + 16;
pub const NECROSIS: u8 = STATE + 17;
pub const NECROSIS_RIM: u8 = STATE + 18;
pub const BONE_OEDEMA: u8 = STATE + 19;
pub const CYST: u8 = STATE + 20;
pub const OSTEOPHYTE: u8 = STATE + 21;
pub const WORN: u8 = STATE + 22;
pub const WORN_OFF: u8 = STATE + 23;
pub const LABRAL_TEAR: u8 = STATE + 24;
pub const EFFUSION: u8 = STATE + 25;
pub(super) const N_LATE_STATE: usize = 26;

const LUDO: &str = "10.1002/brb3.2769, 42 meningiomas and white matter";
const NOGUCHI: &str = "10.1007/s002340050726, 1.5 T";
const HERNETH: &str = "10.1148/radiol.2253011707";
const KOYUN: &str = "10.3390/diagnostics15131634, osteitis and normal bone";
const KOLLER: &str = "Koller 2020";

const fn state(name: &'static str, label: u8, host: u8, v: [V; 4]) -> State {
    State {
        name,
        label: LABEL + 3 + label,
        host: Some(host),
        t1: [v[0]; 2],
        t2: [v[1]; 2],
        pd: v[2],
        adc: v[3],
    }
}

const fn like(name: &'static str, label: u8, host: u8) -> State {
    state(name, label, host, [a(1.0); 4])
}

/// T1, T2, PD and ADC over the host.
pub(super) const LATE_STATES: [State; N_LATE_STATE] = [
    state(
        "meningioma",
        0,
        WHITE,
        [d(1.73, LUDO), d(1.29, LUDO), d(1.32, LUDO), d(1.28, LUDO)],
    ),
    state("abscess_rim", 1, WHITE, [a(1.4), a(0.75), a(1.05), a(1.2)]),
    // Pus: 0.63e-3 mm^2/s over the 0.70 of white matter.
    state(
        "abscess_core",
        2,
        WHITE,
        [a(2.6), a(3.0), a(1.2), d(0.9, NOGUCHI)],
    ),
    state(
        "metastasis",
        3,
        WHITE,
        [a(1.7), a(1.6), a(1.1), d(1.34, NOGUCHI)],
    ),
    State {
        t1: [a(0.6), a(1.2)],
        t2: [a(1.0), a(2.0)],
        ..like("cavernoma", 4, WHITE)
    },
    // The iron of `haemosiderin`.
    state("cavernoma_rim", 5, WHITE, [a(1.1), a(0.5), a(0.9), a(1.0)]),
    state(
        "hippocampal_sclerosis",
        6,
        DEEP,
        [a(1.15), a(1.25), a(1.05), a(1.2)],
    ),
    state(
        "vertebral_fracture",
        7,
        VERTEBRAL,
        [a(1.7), d(1.44, KOYUN), a(1.1), d(0.98, HERNETH)],
    ),
    state(
        "vertebral_metastasis",
        8,
        VERTEBRAL,
        [a(1.9), a(1.5), a(1.1), d(0.42, HERNETH)],
    ),
    state(
        "modic_1",
        9,
        VERTEBRAL,
        [a(1.6), d(1.44, KOYUN), a(1.1), a(1.2)],
    ),
    state("modic_2", 9, VERTEBRAL, [a(0.75), a(1.2), a(1.1), a(0.8)]),
    state("modic_3", 9, VERTEBRAL, [a(1.5), a(0.5), a(0.5), a(0.8)]),
    like("canal_stenosis", 10, LIGAMENT),
    state(
        "thyroid_nodule_solid",
        11,
        THYROID,
        [a(1.3), a(1.3), a(1.05), a(1.0)],
    ),
    like("thyroid_nodule_cystic", 11, FLUID),
    // Lymphatic tissue, as the spleen is.
    state("lymph_node", 12, SPLEEN, [a(1.0), a(1.15), a(1.0), a(1.1)]),
    State {
        host: None,
        ..state(
            "cord_lesion",
            13,
            NUCLEUS,
            [a(1.25), a(1.5), a(1.1), a(1.3)],
        )
    },
    state(
        "necrotic_bone",
        14,
        MARROW,
        [a(1.05), a(0.95), a(0.95), a(1.0)],
    ),
    state("necrosis_rim", 15, MARROW, [a(2.2), a(0.4), a(0.4), a(1.0)]),
    // Water in the place of fat, so with the shift of water: the T1 and T2 of muscle times these.
    state(
        "marrow_oedema",
        16,
        MUSCLE,
        [a(0.95), a(2.6), a(1.0), a(1.0)],
    ),
    like("bone_cyst", 17, FLUID),
    like("osteophyte", 18, MARROW),
    state(
        "cartilage_worn",
        19,
        CARTILAGE,
        [d(1.2, "Mittal 2019"), d(1.33, KOLLER), a(1.0), a(1.0)],
    ),
    like("cartilage_worn_off", 19, FLUID),
    like("labral_tear", 20, FLUID),
    like("effusion", 21, FLUID),
];

/// The states that take up contrast agent, by [`super::states::AGENT_R1`].
pub(super) const ENHANCING: [u8; 4] = [RIM, MENINGIOMA, ABSCESS_RIM, METASTASIS];
/// The diseases that have one of them, so that a spec may give agent.
pub(super) const TAKES_AGENT: [&str; 4] = ["tumour", "meningioma", "abscess", "metastases"];
/// Of these, a tumour and a haemorrhage a patient has one.
pub(super) const MASSES: [&str; 4] = ["meningioma", "subdural_haematoma", "abscess", "metastases"];
