//! The patient twin: a seeded virtual patient, independent of any scanner. SIMULATED data only;
//! it supports no diagnostic claim. Anatomies and pathologies are table rows; [`build`] turns a
//! [`Spec`] into a [`Patient`] (a scene, a material table and the record of what was drawn), and
//! [`render`] or the CUDA kernel samples it on a slice grid.

pub mod brain;
mod cartilage;
pub mod draw;
pub mod knee;
mod ms;
mod relaxation;
pub mod render;
pub mod shape;
pub mod states;
mod stroke;
pub mod tissue;
mod tumour;
pub mod values;

use crate::core::error::{Error, Result};
use draw::{Block, Draws, Rec, Record, put};
use render::Grid;
use shape::Scene;

/// What the caller asks for; `None` fields are drawn from the seed.
#[derive(Clone, Debug, Default)]
pub struct Spec {
    pub anatomy: String,
    pub pathology: String,
    pub seed: u64,
    pub stage: Option<String>,
    pub severity: Option<f64>,
    pub hours: Option<f64>,
    pub territory: Option<String>,
    pub contrast_agent: bool,
    /// Give a knee its (assumed) ADC map.
    pub knee_adc: bool,
}

/// The acquisition grid: `matrix` and `fov` are `(y, x)`, `fov` in mm.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub matrix: (usize, usize),
    pub fov: (f64, f64),
    pub field_t: f64,
    pub slice_index: i32,
    /// A slice of a volume at this height, mm, in place of `slice_index`.
    pub z_mm: Option<f64>,
    pub oversample: usize,
}

pub struct Patient {
    pub scene: Scene,
    pub table: Vec<f32>,
    pub grid: Grid,
    pub record: Record,
    pub adc_known: bool,
    pub slice_mm: f64,
}

pub enum Anat {
    Brain(brain::Brain),
    Knee(knee::Knee),
}

struct Anatomy {
    name: &'static str,
    /// The lowest and highest field with values, T.
    fields: (f64, f64),
    slice_mm: f64,
    /// How far from the reference slice a volume may reach, mm.
    z_limit: f64,
    adc_known: bool,
    build: fn(&mut Draws, &mut Scene, &mut Record, f64) -> Anat,
}

const ANATOMIES: [Anatomy; 2] = [
    Anatomy {
        name: "brain",
        fields: relaxation::FIELDS,
        slice_mm: 5.0,
        z_limit: 60.0,
        adc_known: true,
        build: |d, s, r, _| Anat::Brain(brain::build(d, s, r)),
    },
    Anatomy {
        name: "knee",
        fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
        slice_mm: 3.0,
        z_limit: 30.0,
        adc_known: false,
        build: |d, s, r, z| Anat::Knee(knee::build(d, s, r, z)),
    },
];

/// What a pathology edits.
pub struct Ctx<'a> {
    pub spec: &'a Spec,
    pub anat: &'a Anat,
    pub z: f64,
    pub scene: &'a mut Scene,
    pub draws: Draws,
    pub record: &'a mut Record,
    pub course: values::Course,
    /// The slice belongs to a volume: lesions are bodies with an extent in z.
    pub volume: bool,
}

struct Pathology {
    name: &'static str,
    anatomy: &'static str,
    stages: &'static [&'static str],
    /// The coarsest pixel that still resolves it.
    max_pixel_mm: f64,
    apply: fn(&mut Ctx) -> Result<()>,
}

const PATHOLOGIES: [Pathology; 5] = [
    Pathology {
        name: "healthy",
        anatomy: "",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        apply: |_| Ok(()),
    },
    Pathology {
        name: "multiple_sclerosis",
        anatomy: "brain",
        stages: &[],
        max_pixel_mm: 2.0,
        apply: ms::apply,
    },
    Pathology {
        name: "stroke",
        anatomy: "brain",
        stages: &stroke::STAGES,
        max_pixel_mm: f64::INFINITY,
        apply: stroke::apply,
    },
    Pathology {
        name: "tumour",
        anatomy: "brain",
        stages: &[],
        max_pixel_mm: f64::INFINITY,
        apply: tumour::apply,
    },
    Pathology {
        name: "cartilage_damage",
        anatomy: "knee",
        stages: &[],
        max_pixel_mm: 0.7,
        apply: cartilage::apply,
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

fn refuse<T>(why: String) -> Result<T> {
    Err(Error::Value(format!("patient_twin: {why}")))
}

fn rows(spec: &Spec) -> Result<(&'static Anatomy, &'static Pathology)> {
    let Some(a) = ANATOMIES.iter().find(|a| a.name == spec.anatomy) else {
        let known: Vec<&str> = ANATOMIES.iter().map(|a| a.name).collect();
        return refuse(format!(
            "unknown anatomy '{}'; known {known:?}",
            spec.anatomy
        ));
    };
    let Some(p) = PATHOLOGIES.iter().find(|p| p.name == spec.pathology) else {
        let known: Vec<&str> = PATHOLOGIES.iter().map(|p| p.name).collect();
        return refuse(format!(
            "unknown pathology '{}'; known {known:?}",
            spec.pathology
        ));
    };
    if !p.anatomy.is_empty() && p.anatomy != a.name {
        return refuse(format!(
            "pathology '{}' belongs to anatomy '{}', not '{}'",
            p.name, p.anatomy, a.name
        ));
    }
    if let Some(s) = &spec.stage
        && !p.stages.contains(&s.as_str())
    {
        return match p.stages.is_empty() {
            true => refuse(format!("pathology '{}' takes no stage", p.name)),
            false => refuse(format!("unknown stage '{s}'; known {:?}", p.stages)),
        };
    }
    let stroke_only = [
        ("hours", spec.hours.is_some()),
        ("territory", spec.territory.is_some()),
    ];
    for (name, given) in stroke_only {
        if given && p.name != "stroke" {
            return refuse(format!(
                "{name} is a stroke option; pathology is '{}'",
                p.name
            ));
        }
    }
    if spec.contrast_agent && p.name != "tumour" {
        return refuse(format!(
            "contrast_agent is a tumour option; pathology is '{}'",
            p.name
        ));
    }
    if spec.knee_adc && a.name != "knee" {
        return refuse(format!(
            "knee_adc is a knee option; anatomy is '{}'",
            a.name
        ));
    }
    if let Some(s) = spec.severity {
        if p.name == "healthy" {
            return refuse("severity has no meaning for a healthy patient".into());
        }
        if !(s > 0.0 && s <= 1.0) {
            return refuse(format!("severity must be in (0, 1], got {s}"));
        }
    }
    Ok((a, p))
}

pub fn build(spec: &Spec, req: &Request) -> Result<Patient> {
    let (a, p) = rows(spec)?;
    if !(a.fields.0..=a.fields.1).contains(&req.field_t) {
        return refuse(format!(
            "{} has no cited values at {} T; it has {} to {} T",
            a.name, req.field_t, a.fields.0, a.fields.1
        ));
    }
    let (ny, nx) = req.matrix;
    let (fy, fx) = req.fov;
    if ny == 0 || nx == 0 || req.oversample == 0 || !(fy > 0.0 && fx > 0.0) {
        return refuse("matrix, fov_mm and oversample must be positive".into());
    }
    let pixel = (fy / ny as f64).max(fx / nx as f64);
    if pixel > p.max_pixel_mm {
        return refuse(format!(
            "{} needs a pixel of at most {} mm, got {pixel:.3} mm",
            p.name, p.max_pixel_mm
        ));
    }
    let z = render::slice_z(req, a.slice_mm, a.z_limit)?;
    let mut record = Record::new();
    put(&mut record, "simulated", Rec::S("SIMULATED".into()));
    put(&mut record, "anatomy", Rec::S(a.name.into()));
    put(&mut record, "pathology", Rec::S(p.name.into()));
    put(&mut record, "seed", Rec::I(spec.seed as i64));
    put(&mut record, "slice_z_mm", Rec::F(z));
    let knee = a.name == "knee";
    let known = relaxation::status_of(knee, req.field_t).name();
    put(&mut record, "relaxation_status", Rec::S(known.into()));
    let mut scene = Scene::default();
    let anat = (a.build)(
        &mut Draws::new(spec.seed, Block::Anatomy),
        &mut scene,
        &mut record,
        z,
    );
    let mut ctx = Ctx {
        spec,
        anat: &anat,
        z,
        scene: &mut scene,
        draws: Draws::new(spec.seed, Block::Pathology),
        record: &mut record,
        course: values::Course {
            hours: 0.0,
            agent: false,
            field_t: req.field_t,
            knee,
            no_adc: knee && !spec.knee_adc,
        },
        volume: req.z_mm.is_some(),
    };
    (p.apply)(&mut ctx)?;
    let course = ctx.course;
    let table = values::table(spec.seed, &course);
    let grid = Grid::new(req, z);
    Ok(Patient {
        scene,
        table,
        grid,
        record,
        adc_known: a.adc_known || spec.knee_adc,
        slice_mm: a.slice_mm,
    })
}

#[cfg(test)]
mod tests;
