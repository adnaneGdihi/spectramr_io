//! The anatomies and pathologies the twin can draw, one row each.

use super::late_rows::MORE;
use super::*;

pub enum Anat {
    Brain(brain::Brain),
    Knee(knee::Knee),
    Heart(heart::Heart),
    Abdomen(abdomen::Abdomen),
    Prostate(prostate::Prostate),
    Breast(breast::Breast),
    Lumbar(lumbar::Lumbar),
    Neck(neck::Neck),
    Shoulder(shoulder::Shoulder),
    Fetus,
    Female(torso::female::Female),
    Thorax(thorax::Thorax),
    Hip(hip::Hip),
}

/// Draws an anatomy at a slice height and a phase; the last is the patient and what its diseases change.
type Build = fn(&mut Draws, &mut Scene, &mut Record, f64, Phase, (&Spec, Before)) -> Result<Anat>;

pub(super) struct Anatomy {
    pub name: &'static str,
    /// The lowest and highest field with values, T.
    pub fields: (f64, f64),
    pub slice_mm: f64,
    /// How far from the reference slice a volume may reach, mm.
    pub z_limit: f64,
    pub adc_known: bool,
    /// Whether breathing and the heartbeat move it.
    pub moves: (bool, bool),
    pub build: Build,
}

pub(super) const ANATOMIES: [Anatomy; 13] = [
    Anatomy {
        name: "brain",
        fields: relaxation::FIELDS,
        slice_mm: 5.0,
        z_limit: 60.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, h| {
            let sizes = sizes::of(h.0)?;
            Ok(Anat::Brain(brain::build(d, s, r, h, sizes)))
        },
    },
    Anatomy {
        name: "knee",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 30.0,
        adc_known: false,
        moves: (false, false),
        build: |d, s, r, z, _, h| Ok(Anat::Knee(knee::build(d, s, r, z, h.0))),
    },
    Anatomy {
        name: "heart",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 8.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (true, true),
        build: |d, s, r, z, p, h| Ok(Anat::Heart(heart::build(d, s, r, z, p, h)?)),
    },
    Anatomy {
        name: "abdomen",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 5.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (true, false),
        build: |d, s, r, z, p, h| Ok(Anat::Abdomen(abdomen::build(d, s, r, z, p, h))),
    },
    Anatomy {
        name: "prostate",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (true, false),
        build: |d, s, r, _, p, h| Ok(Anat::Prostate(prostate::build(d, s, r, p, h)?)),
    },
    Anatomy {
        name: "breast",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 4.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, _| Ok(Anat::Breast(breast::build(d, s, r))),
    },
    Anatomy {
        name: "lumbar_spine",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 4.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, h| Ok(Anat::Lumbar(lumbar::build(d, s, r, h))),
    },
    Anatomy {
        name: "neck",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 4.0,
        z_limit: 60.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, h| Ok(neck::build(d, s, r, h.0)),
    },
    Anatomy {
        name: "shoulder",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 60.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, _| Ok(Anat::Shoulder(shoulder::build(d, s, r))),
    },
    Anatomy {
        name: "fetus",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 4.0,
        z_limit: 260.0,
        adc_known: true,
        moves: (true, false),
        build: |d, s, r, _, p, h| Ok(fetus::build(d, s, r, p, h.0)),
    },
    Anatomy {
        name: "female_pelvis",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 4.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (true, false),
        build: |d, s, r, _, p, h| Ok(Anat::Female(torso::female::build(d, s, r, p, h.0))),
    },
    thorax::ANATOMY,
    super::late_rows::HIP,
];

#[derive(Clone, Copy)]
pub(super) struct Pathology {
    pub name: &'static str,
    pub anatomy: &'static str,
    pub stages: &'static [&'static str],
    /// The coarsest pixel that still resolves it.
    pub max_pixel_mm: f64,
    /// It changes an organ throughout, so focal lesions are painted over it.
    pub whole_organ: bool,
    pub apply: fn(&mut Ctx) -> Result<()>,
}

pub(super) const PATHOLOGIES: [Pathology; 41] = [
    Pathology {
        name: "healthy",
        anatomy: "",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: |_| Ok(()),
    },
    Pathology {
        name: "multiple_sclerosis",
        anatomy: "brain",
        stages: &[],
        max_pixel_mm: 2.0,
        whole_organ: false,
        apply: ms::apply,
    },
    Pathology {
        name: "stroke",
        anatomy: "brain",
        stages: &stroke::STAGES,
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: stroke::apply,
    },
    Pathology {
        name: "tumour",
        anatomy: "brain",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: tumour::apply,
    },
    Pathology {
        name: "cartilage_damage",
        anatomy: "knee",
        stages: &[],
        max_pixel_mm: 0.7,
        whole_organ: false,
        apply: cartilage::apply,
    },
    Pathology {
        name: "infarct",
        anatomy: "heart",
        stages: &heart::STAGES,
        max_pixel_mm: 3.6,
        whole_organ: false,
        apply: heart::infarct,
    },
    Pathology {
        name: "liver_lesion",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: abdomen::lesion,
    },
    Pathology {
        name: "fatty_liver",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: abdomen::fatty,
    },
    Pathology {
        name: "cancer",
        anatomy: "prostate",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: false,
        apply: prostate::cancer,
    },
    Pathology {
        name: "dementia",
        anatomy: "brain",
        stages: &atrophy::PATTERNS,
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: before::apply,
    },
    Pathology {
        name: "hypertrophic_cardiomyopathy",
        anatomy: "heart",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: before::apply,
    },
    Pathology {
        name: "dilated_cardiomyopathy",
        anatomy: "heart",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: before::apply,
    },
    Pathology {
        name: "ligament_tear",
        anatomy: "knee",
        stages: &ligament::TEARS,
        max_pixel_mm: 0.7,
        whole_organ: false,
        apply: ligament::tear,
    },
    Pathology {
        name: "meniscus_tear",
        anatomy: "knee",
        stages: &ligament::CLEFTS,
        max_pixel_mm: 0.7,
        whole_organ: false,
        apply: ligament::meniscus,
    },
    Pathology {
        name: "breast_cancer",
        anatomy: "breast",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: false,
        apply: breast::cancer,
    },
    Pathology {
        name: "disc_degeneration",
        anatomy: "lumbar_spine",
        stages: &[],
        max_pixel_mm: 2.5,
        whole_organ: false,
        apply: spine_disease::degeneration,
    },
    Pathology {
        name: "disc_herniation",
        anatomy: "lumbar_spine",
        stages: &[],
        max_pixel_mm: 1.5,
        whole_organ: false,
        apply: spine_disease::herniation,
    },
    Pathology {
        name: "cuff_tear",
        anatomy: "shoulder",
        stages: &[],
        max_pixel_mm: 1.5,
        whole_organ: false,
        apply: shoulder::tear,
    },
    Pathology {
        name: "white_matter_disease",
        anatomy: "brain",
        stages: &[],
        max_pixel_mm: 2.0,
        whole_organ: true,
        apply: vascular::white_matter,
    },
    Pathology {
        name: "haemorrhage",
        anatomy: "brain",
        stages: &vascular::STAGES,
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: vascular::haemorrhage,
    },
    Pathology {
        name: "renal_cyst",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::cyst,
    },
    Pathology {
        name: "renal_cancer",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::renal_cancer,
    },
    Pathology {
        name: "hydronephrosis",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::hydronephrosis,
    },
    Pathology {
        name: "polycystic_kidneys",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: torso::polycystic,
    },
    Pathology {
        name: "cirrhosis",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: torso::cirrhosis,
    },
    Pathology {
        name: "gallstones",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: false,
        apply: torso::gallstones,
    },
    Pathology {
        name: "pancreatic_cancer",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: false,
        apply: torso::pancreatic_cancer,
    },
    Pathology {
        name: "liver_metastases",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::metastases,
    },
    Pathology {
        name: "haemangioma",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::haemangioma,
    },
    Pathology {
        name: "splenomegaly",
        anatomy: "abdomen",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: true,
        apply: torso::splenomegaly,
    },
    Pathology {
        name: "benign_hyperplasia",
        anatomy: "prostate",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: true,
        apply: torso::hyperplasia,
    },
    Pathology {
        name: "fibroid",
        anatomy: "female_pelvis",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::fibroid,
    },
    Pathology {
        name: "ovarian_cyst",
        anatomy: "female_pelvis",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        whole_organ: false,
        apply: torso::ovarian_cyst,
    },
    Pathology {
        name: "endometrial_cancer",
        anatomy: "female_pelvis",
        stages: &[],
        max_pixel_mm: 3.2,
        whole_organ: false,
        apply: torso::endometrial_cancer,
    },
    chest_disease::ROWS[0],
    chest_disease::ROWS[1],
    chest_disease::ROWS[2],
    chest_disease::ROWS[3],
    chest_disease::ROWS[4],
    chest_disease::ROWS[5],
    chest_disease::ROWS[6],
];

/// Every pathology, those of [`super::late_rows`] last.
pub(super) fn pathologies() -> impl Iterator<Item = &'static Pathology> {
    PATHOLOGIES.iter().chain(&MORE)
}

/// Every valid `(anatomy, pathology, stage)`.
pub fn list() -> Vec<(&'static str, &'static str, Option<&'static str>)> {
    let mut out = Vec::new();
    for a in &ANATOMIES {
        for p in pathologies().filter(|p| p.anatomy.is_empty() || p.anatomy == a.name) {
            if p.stages.is_empty() {
                out.push((a.name, p.name, None));
            }
            out.extend(p.stages.iter().map(|&s| (a.name, p.name, Some(s))));
        }
    }
    out
}
