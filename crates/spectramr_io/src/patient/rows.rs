//! The anatomies and pathologies the twin can draw, one row each.

use super::*;

pub enum Anat {
    Brain(brain::Brain),
    Knee(knee::Knee),
    Heart(heart::Heart),
    Abdomen(abdomen::Abdomen),
    Prostate(prostate::Prostate),
}

/// Draws an anatomy at a slice height and a phase; the last is the patient and its infarct.
type Build = fn(
    &mut Draws,
    &mut Scene,
    &mut Record,
    f64,
    Phase,
    (&Spec, Option<ventricle::Region>),
) -> Result<Anat>;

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

pub(super) const ANATOMIES: [Anatomy; 5] = [
    Anatomy {
        name: "brain",
        fields: relaxation::FIELDS,
        slice_mm: 5.0,
        z_limit: 60.0,
        adc_known: true,
        moves: (false, false),
        build: |d, s, r, _, _, (spec, _)| {
            let sizes = sizes::of(spec)?;
            Ok(Anat::Brain(brain::build(d, s, r, sizes)))
        },
    },
    Anatomy {
        name: "knee",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 30.0,
        adc_known: false,
        moves: (false, false),
        build: |d, s, r, z, _, _| Ok(Anat::Knee(knee::build(d, s, r, z))),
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
        build: |d, s, r, _, p, _| Ok(Anat::Abdomen(abdomen::build(d, s, r, p))),
    },
    Anatomy {
        name: "prostate",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 160.0,
        adc_known: true,
        moves: (true, false),
        build: |d, s, r, _, p, _| Ok(Anat::Prostate(prostate::build(d, s, r, p))),
    },
];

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

pub(super) const PATHOLOGIES: [Pathology; 9] = [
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
];

/// Every valid `(anatomy, pathology, stage)`.
pub fn list() -> Vec<(&'static str, &'static str, Option<&'static str>)> {
    let mut out = Vec::new();
    for a in &ANATOMIES {
        for p in PATHOLOGIES
            .iter()
            .filter(|p| p.anatomy.is_empty() || p.anatomy == a.name)
        {
            if p.stages.is_empty() {
                out.push((a.name, p.name, None));
            }
            out.extend(p.stages.iter().map(|&s| (a.name, p.name, Some(s))));
        }
    }
    out
}
