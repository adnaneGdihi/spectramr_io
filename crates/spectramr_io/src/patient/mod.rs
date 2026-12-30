//! The patient twin: a seeded virtual patient, independent of any scanner. SIMULATED data only;
//! it supports no diagnostic claim. Anatomies and pathologies are table rows; [`build`] turns a
//! [`Spec`] into a [`Patient`] (a scene, a material table and the record of what was drawn), and
//! [`render`] or the CUDA kernel samples it on a slice grid.

pub mod abdomen;
mod atrophy;
mod before;
pub mod body;
pub mod brain;
pub mod breast;
mod cardiomyopathy;
mod cartilage;
mod chest_disease;
mod chest_heart;
mod chest_vessels;
mod chest_wall;
mod cleft;
pub mod detail;
mod diseases;
pub mod draw;
mod extra_axial;
mod fetal_growth;
mod fetal_organs;
pub mod fetus;
mod focal;
mod head;
pub mod heart;
mod heart_parts;
mod height;
mod hip;
mod hip_disease;
mod joint_disease;
pub mod knee;
mod late;
mod late_rows;
mod ligament;
pub mod lumbar;
mod ms;
pub mod neck;
mod neck_disease;
pub mod organs;
mod pancreas;
pub mod parts;
mod pelvis;
pub mod prostate;
mod reach;
mod relaxation;
pub mod render;
pub mod right;
mod rows;
pub mod shape;
pub mod shoulder;
pub mod sizes;
mod spine_disease;
mod spread;
pub mod states;
mod stroke;
mod structure;
pub mod thorax;
pub mod tissue;
mod torso;
pub use torso::body_heights;
mod true_arch;
mod true_base;
mod true_brain;
mod true_neck;
mod true_spine;
mod tumour;
pub mod values;
mod vascular;
pub mod ventricle;
mod wall;

use crate::core::error::{Error, Result};
pub use before::Before;
pub use diseases::Disease;
use draw::{Block, Draws, Rec, Record, put};
use render::Grid;
use rows::{ANATOMIES, Anatomy, Pathology, pathologies};
pub use rows::{Anat, list};
use shape::Scene;
use values::Pool;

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
    /// Between-patient coefficient of variation of `t1, t2, pd, adc`; `None` is
    /// [`states::CV`] for all four.
    pub tissue_cv: Option<[f64; 4]>,
    /// Between-patient coefficient of variation of the height of a head; `None` is one height for all.
    pub head_height_cv: Option<f64>,
    /// Factors on the drawn size of a head, its brain and its ventricles; `None` leaves them.
    pub sizes: Option<sizes::Sizes>,
    /// A factor on the lengths of a prostate; `None` leaves the drawn one.
    pub gland: Option<f64>,
    /// Factors on T1, T2, PD and ADC of tissues by name.
    pub tissue_scale: Vec<(String, [f64; 4])>,
    /// How a heart works; `None` is a healthy one whose infarct moves like the rest.
    pub heart: Option<ventricle::Function>,
    /// Further diseases of the same patient.
    pub also: Vec<Disease>,
    /// Structures to draw beyond the plain anatomy, of [`detail`].
    pub details: Vec<String>,
}

/// Where the patient is in the breath (0 end-expiration, 1 end-inspiration) and in the heartbeat (0
/// end-diastole, 1 end-systole, more after a long pause). The geometry deforms with both; the tissue values do not.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Phase {
    pub breath: f64,
    pub beat: f64,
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
    pub phase: Phase,
}

pub struct Patient {
    pub scene: Scene,
    pub table: Vec<f32>,
    /// The fat of a patient whose cells mix water and fat; `table` is then the water. The patient is
    /// the mean of the two.
    pub fat_table: Option<Vec<f32>>,
    pub grid: Grid,
    pub record: Record,
    pub adc_known: bool,
    pub slice_mm: f64,
}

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

impl Ctx<'_> {
    /// The severity asked for, or one drawn from `lo` to `hi`.
    fn severity(&mut self, lo: f64, hi: f64) -> f64 {
        let drawn = self.draws.range(lo, hi);
        self.spec.severity.unwrap_or(drawn)
    }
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
    // Two joints may have a disease of one name.
    let named = || pathologies().filter(|p| p.name == spec.pathology);
    let Some(p) = named().find(|p| p.anatomy == a.name).or(named().next()) else {
        let known: Vec<&str> = pathologies().map(|p| p.name).collect();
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
    if spec.contrast_agent && !late::TAKES_AGENT.contains(&p.name) {
        return refuse(format!(
            "contrast_agent is a tumour option, or one of {:?}; pathology is '{}'",
            &late::TAKES_AGENT[1..],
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
    let (a, parts) = diseases::parts(spec)?;
    let cv = spread::check(spec.tissue_cv)?;
    sizes::check_gland(spec, a.name)?;
    let (own, larger) = (height::drawn(spec)?, sizes::of(spec)?.head);
    let taller = own * larger;
    let (spec, before) = &before::prepare(spec, a.name, &parts)?;
    if !(a.fields.0..=a.fields.1).contains(&req.field_t) {
        return refuse(format!(
            "{} has no cited values at {} T; it has {} to {} T",
            a.name, req.field_t, a.fields.0, a.fields.1
        ));
    }
    let Phase { breath, beat } = req.phase;
    for (name, at, moves, most) in [
        ("breath", breath, a.moves.0, 1.0),
        ("beat", beat, a.moves.1, heart::STRONGEST),
    ] {
        if !(0.0..=most).contains(&at) {
            return refuse(format!("{name} must be in [0, {most}], got {at}"));
        }
        if at != 0.0 && !moves {
            return refuse(format!(
                "anatomy '{}' does not move with the {name}",
                a.name
            ));
        }
    }
    let (ny, nx) = req.matrix;
    let (fy, fx) = req.fov;
    if ny == 0 || nx == 0 || req.oversample == 0 || !(fy > 0.0 && fx > 0.0) {
        return refuse("matrix, fov_mm and oversample must be positive".into());
    }
    let pixel = (fy / ny as f64).max(fx / nx as f64);
    if let Some(p) = parts.iter().map(|p| p.row).find(|p| pixel > p.max_pixel_mm) {
        return refuse(format!(
            "{} needs a pixel of at most {} mm, got {pixel:.3} mm",
            p.name, p.max_pixel_mm
        ));
    }
    let z = render::slice_z(
        req,
        a.slice_mm,
        head::reach(spec, a.name, a.z_limit),
        detail::far(spec),
    )?;
    let mut record = Record::new();
    put(&mut record, "simulated", Rec::S("SIMULATED".into()));
    put(&mut record, "anatomy", Rec::S(a.name.into()));
    let names: Vec<&str> = parts.iter().map(|p| p.row.name).collect();
    put(&mut record, "pathology", Rec::S(names.join("+")));
    put(&mut record, "seed", Rec::I(spec.seed as i64));
    put(&mut record, "slice_z_mm", Rec::F(z));
    let (brain, knee) = (a.name == "brain", a.name == "knee");
    let known = match brain || (knee && req.field_t == relaxation::KNEE_FIELD) {
        true => relaxation::status(req.field_t).name(),
        false => tissue::Status::Assumption.name(),
    };
    put(&mut record, "relaxation_status", Rec::S(known.into()));
    if spec.tissue_cv.is_some() {
        put(&mut record, "tissue_cv", draw::floats(&cv));
        let status = tissue::Status::Assumption.name();
        put(&mut record, "tissue_cv_status", Rec::S(status.into()));
    }
    let scale = values::scales(&spec.tissue_scale)?;
    let mut scene = Scene::default();
    detail::note(spec, &mut record);
    let anat = (a.build)(
        &mut Draws::new(spec.seed, Block::Anatomy),
        &mut scene,
        &mut record,
        z,
        req.phase,
        (spec, *before),
    )?;
    let mut ctx = Ctx {
        spec,
        anat: &anat,
        z,
        scene: &mut scene,
        draws: parts[0].draws(),
        record: &mut record,
        course: values::Course {
            hours: 0.0,
            agent: false,
            field_t: req.field_t,
            brain,
            fat_fraction: None,
            no_adc: knee && !spec.knee_adc,
            cv,
            scale,
        },
        volume: req.z_mm.is_some(),
    };
    let mut listed = Vec::new();
    for part in &parts {
        ctx.spec = &part.spec;
        ctx.draws = part.draws();
        let start = ctx.record.len();
        (part.row.apply)(&mut ctx)?;
        if parts.len() > 1 {
            let mut own = Record::new();
            put(&mut own, "pathology", Rec::S(part.row.name.into()));
            own.extend(ctx.record.split_off(start));
            listed.push(Rec::M(own));
        }
    }
    if parts.len() > 1 {
        put(ctx.record, "diseases", Rec::L(listed));
        let rule = "where lesions overlap, the disease listed later wins (assumption)";
        put(ctx.record, "overlap_rule", Rec::S(rule.into()));
        if parts.iter().any(|p| p.spec.contrast_agent) {
            put(ctx.record, "contrast_agent", Rec::S("yes".into()));
        }
    }
    let course = ctx.course;
    if spec.tissue_cv.is_some() || !spec.tissue_scale.is_empty() {
        spread::physical(&scene, &course)?;
    }
    let of = |pool| values::table(spec.seed, &course, pool);
    let (table, fat_table) = match course.fat_fraction {
        Some(_) => (of(Pool::Water), Some(of(Pool::Fat))),
        None => (of(Pool::Whole), None),
    };
    if spec.sizes.is_some() {
        height::points(&mut record, larger);
    }
    if let Some(cv) = spec.head_height_cv {
        height::stretch(&mut record, cv, own);
    }
    let grid = Grid::new(req, z / taller);
    Ok(Patient {
        scene: reach::slice(scene, grid.z),
        table,
        fat_table,
        grid,
        record,
        adc_known: a.adc_known || spec.knee_adc,
        slice_mm: a.slice_mm,
    })
}

#[cfg(test)]
mod detail_tests;
#[cfg(test)]
mod tests;
