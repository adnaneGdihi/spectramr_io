//! The analytic heart: a short-axis slice, so y runs from the anterior to the inferior wall and the
//! diaphragm and liver lie below. Contraction shrinks the cavities and thickens the walls at
//! constant myocardial volume; breathing carries the heart towards the feet, which in this oblique
//! plane is partly down and mostly through the slice. Blood does not flow.

use super::before::Before;
use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::right::{HUB, RADII, Right, STAYS};
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::ventricle::{Beating, Region};
use super::wall::Ventricle;
use super::{Anat, Ctx, Phase, Spec, heart_parts};
use crate::core::error::{Error, Result};

pub struct Heart {
    /// Centre of the left ventricle and its radii at the drawn phase, mm.
    pub centre: [f64; 3],
    pub endo: f64,
    pub epi: f64,
    /// The radii in the middle of an infarct; those above without a function.
    pub region: [f64; 2],
}

/// Cavity radius at end-systole over end-diastole, and what the shorter ventricle adds to the
/// section of its wall.
pub(super) const EJECTION: f64 = 0.64;
pub(super) const SHORTENING: f64 = 0.136;
/// Half-length of the ventricle, mm.
pub(super) const LENGTH: f64 = 46.0;
/// Half-length in mm of the ellipsoid of a lesion that goes through the whole wall.
pub(super) const LESION: f64 = 30.0;
/// The draws of the ventricle's function: a block after every disease's.
const FUNCTION: u64 = 1 << 20;
/// The strongest beat of an irregular rhythm.
pub const STRONGEST: f64 = 1.5;
/// Share of the liver's excursion the heart follows, and its direction (y, z).
pub(super) const FOLLOWS: f64 = 0.6;
const TILT: [f64; 2] = [0.5, -0.87];

/// Radius of the outer wall whose section is that of the diastolic one, grown by the shortening.
pub fn outer(endo: f64, diastole: (f64, f64), contraction: f64) -> f64 {
    let wall = diastole.1.powi(2) - diastole.0.powi(2);
    (endo * endo + wall * (1.0 + SHORTENING * contraction)).sqrt()
}

/// `slice_z` is the height of the slice and `before` what a disease of the wall changes, both read only by a patient
/// whose [`Spec::heart`] is given.
pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    slice_z: f64,
    phase: Phase,
    (spec, before): (&Spec, Before),
) -> Result<Heart> {
    let size = dr.range(0.94, 1.06);
    let rest = dr.range(22.0, 27.0);
    let wall = dr.range(8.0, 10.5);
    let right = dr.range(0.9, 1.1);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);
    let (jx, jy) = (dr.range(-5.0, 5.0), dr.range(-4.0, 4.0));

    let cavity = trunk(
        scene,
        [168.0 * size, 118.0 * size],
        14.0,
        16.0,
        breath.lift(),
    );
    let air = mask(&[FAT]);
    for (x, ax) in [(-76.0, 64.0), (78.0, 62.0)] {
        let c = breath.carry([x * size, 0.0, 10.0], 0.5);
        // The lung fills as the diaphragm goes down.
        let a = [
            ax * size,
            80.0 * size,
            130.0 + breath.amplitude * phase.breath,
        ];
        scene.paint(LUNG, air, vec![cavity, solid(c, a)]);
    }
    let shift = FOLLOWS * breath.amplitude * phase.breath;
    let c = [16.0 + jx, -6.0 + jy + TILT[0] * shift, TILT[1] * shift];
    let at = |x: f64, y: f64| [c[0] + x, c[1] + y, c[2]];
    let chest = mask(&[FAT, LUNG]);
    scene.paint(
        LIVER,
        chest,
        vec![
            cavity,
            solid(
                [-48.0, 78.0 + 0.5 * shift, -20.0 - shift],
                [78.0, 38.0, 80.0],
            ),
        ],
    );
    // Pericardial fat, then the right ventricle wrapped around the left one.
    scene.paint(
        FAT,
        chest,
        vec![cavity, solid(at(-14.0, -2.0), [62.0, 45.0, 62.0])],
    );
    let ventricle: Option<(Beating, Ventricle)> = match &spec.heart {
        None => None,
        Some(f) => {
            let share = Draws::own(spec.seed, FUNCTION).unit();
            let b = Beating::new(f, (rest, wall), before.region, share)?;
            Some((b, b.at(phase.beat)))
        }
    };
    let beside = ventricle.map(|(b, _)| (b, Right::new(&b, right)));
    let (rv, thick) = match &beside {
        None => {
            let squeeze = 1.0 - 0.25 * phase.beat;
            let rv = [RADII[0] * right * squeeze, RADII[1] * squeeze, LENGTH];
            (rv, 3.5 / squeeze)
        }
        Some((b, r)) => {
            let rv = r.at(b, phase.beat);
            (rv, 3.5 * r.rest_mm[1] / rv[1])
        }
    };
    let soft = mask(&[FAT, LUNG, LIVER]);
    let shell = [rv[0] + thick, rv[1] + thick, rv[2] + thick];
    let hub = at(HUB[0], HUB[1]);
    scene.paint(MYOCARDIUM, soft, vec![solid(hub, shell)]);
    scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![solid(hub, rv)]);
    let dz = slice_z - c[2];
    let ([endo, epi], cavity_of, wall_of) = match &ventricle {
        None => {
            let endo = rest * (1.0 + (EJECTION - 1.0) * phase.beat);
            let epi = outer(endo, (rest, rest + wall), phase.beat);
            let cavity = solid(c, [endo, endo, LENGTH]);
            ([endo, epi], cavity, solid(c, [epi, epi, LENGTH + wall]))
        }
        Some((_, v)) => (v.radii(false), v.solid(c, dz, false), v.solid(c, dz, true)),
    };
    let any = mask(&[FAT, LUNG, LIVER, BLOOD]);
    scene.paint(MYOCARDIUM, any, vec![wall_of]);
    scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![cavity_of]);
    for angle in [40.0f64, 140.0] {
        let (sn, cs) = angle.to_radians().sin_cos();
        let p = at(0.68 * endo * cs, 0.68 * endo * sn);
        scene.paint(MYOCARDIUM, mask(&[BLOOD]), vec![solid(p, [4.5, 4.5, 25.0])]);
    }
    // Descending aorta, spine and canal.
    scene.paint(BLOOD, chest, vec![column(24.0, 56.0, 11.0, 11.0)]);
    spine(scene, 72.0 * size);
    let [short, long] = ventricle.map_or([LENGTH, LENGTH + wall], |(_, v)| v.healthy.half_lengths);
    let frame = heart_parts::Frame {
        left: c,
        right: hub,
        cavity: [endo, endo, short],
        wall: [epi, epi, long],
        right_cavity: rv,
        right_wall: shell,
        beat: phase.beat,
    };

    put(record, "body_size", Rec::F(size));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "lv_centre_mm", floats(&c));
    put(record, "lv_radii_mm", floats(&[endo, epi]));
    heart_parts::draw(scene, record, spec, &frame);
    let mut region = [endo, epi];
    if let (Some((b, v)), Some((_, r))) = (&ventricle, &beside) {
        region = v.radii(true);
        let mut heart = b.record(phase.beat, dz);
        let mut of = Record::new();
        put(&mut of, "centre_mm", floats(&hub));
        put(&mut of, "rest_mm", floats(&r.rest_mm));
        put(&mut of, "now_mm", floats(&rv));
        let [full, empty] = [0.0, 1.0].map(|beat| r.volume(b, beat));
        put(&mut of, "end_diastolic_ml", Rec::F(full));
        put(&mut of, "end_systolic_ml", Rec::F(empty));
        put(&mut of, "ejection_fraction", Rec::F(1.0 - empty / full));
        put(&mut of, "least_ml", Rec::F(STAYS * full));
        put(&mut of, "volume_ml", Rec::F(r.volume(b, phase.beat)));
        put(&mut heart, "right", Rec::M(of));
        put(record, "heart", Rec::M(heart));
    }
    Ok(Heart {
        centre: c,
        endo,
        epi,
        region,
    })
}

/// A vertebral body at height `y` with the spinal canal behind it.
pub fn spine(scene: &mut Scene, y: f64) {
    let over = mask(&[FAT, LUNG, LIVER, MUSCLE]);
    scene.paint(MUSCLE, over, vec![column(0.0, y + 14.0, 48.0, 16.0)]);
    bone(scene, over, [0.0, y], [21.0, 16.0], 1.5);
    scene.paint(
        BONE,
        over | mask(&[MARROW]),
        vec![column(0.0, y + 21.0, 12.0, 9.0)],
    );
    scene.paint(CSF, mask(&[BONE]), vec![column(0.0, y + 21.0, 8.0, 7.0)]);
}

/// The half-planes of the sector `mid +- half` rad seen from `c`; `half` below 90 degrees.
pub(super) fn sector(c: [f64; 2], mid: f64, half: f64) -> [Con; 2] {
    let edge = |angle: f64, sign: f64| {
        let (sn, cs) = angle.sin_cos();
        Con::Half {
            nx: sign * sn,
            ny: -sign * cs,
            d: sign * (sn * c[0] - cs * c[1]),
        }
    };
    [edge(mid - half, 1.0), edge(mid + half, -1.0)]
}

pub const STAGES: [&str; 2] = ["acute", "chronic"];
/// The artery and the middle of its territory, degrees from the patient's left towards inferior.
const ARTERIES: [(&str, f64); 3] = [("LAD", -105.0), ("LCx", -5.0), ("RCA", 85.0)];

/// Oedema beside an acute infarct, degrees.
const RIM: f64 = 12.0;

/// What the seed or the spec gives an infarct.
struct Infarct {
    severity: f64,
    stage: &'static str,
    artery: &'static str,
    mid: f64,
    half: f64,
}

impl Infarct {
    /// Share of the wall it goes through from the cavity.
    fn depth(&self) -> f64 {
        0.5 + 0.5 * self.severity
    }

    fn new(spec: &Spec, draws: &mut Draws) -> Self {
        let drawn = draws.range(0.25, 1.0);
        let severity = spec.severity.unwrap_or(drawn);
        let given = |s: &String| STAGES.iter().find(|k| *k == s);
        let stage = match spec.stage.as_ref().and_then(given) {
            Some(s) => s,
            None => STAGES[draws.below(STAGES.len())],
        };
        let (artery, degrees) = ARTERIES[draws.below(ARTERIES.len())];
        Infarct {
            severity,
            stage,
            artery,
            mid: (degrees + draws.range(-15.0, 15.0)).to_radians(),
            half: (22.0 + 33.0 * severity).to_radians(),
        }
    }
}

/// The part of the wall that an infarct of `spec`, drawn from `draws`, moves: all of its lesion.
pub fn region(spec: &Spec, draws: &mut Draws) -> Region {
    let i = Infarct::new(spec, draws);
    let chronic = i.stage != STAGES[0];
    let rim = if chronic { 0.0 } else { RIM.to_radians() };
    Region {
        mid: i.mid,
        half: i.half + rim,
        depth: i.depth(),
        chronic,
        thick: None,
    }
}

/// A wedge of the left ventricle's wall that starts at the cavity: with oedema over its full
/// thickness and beyond its edges when acute, a scar when chronic. Without [`Spec::heart`] the wall
/// still contracts and a scar does not thin it.
pub fn infarct(ctx: &mut Ctx) -> Result<()> {
    let Anat::Heart(h) = ctx.anat else {
        return Err(Error::Runtime("patient_twin: infarct needs a heart".into()));
    };
    let drawn = Infarct::new(ctx.spec, &mut ctx.draws);
    let depth = drawn.depth();
    let Infarct {
        severity,
        stage,
        artery,
        mid,
        half,
    } = drawn;
    let c = h.centre;
    let wedge = |half: f64, share: f64| {
        let [endo, epi] = h.region;
        let r = endo + share * (epi - endo) + 0.01;
        let [p, q] = sector([c[0], c[1]], mid, half);
        vec![solid(c, [r, r, LESION * r / epi]), p, q]
    };
    let wall = [MYOCARDIUM];
    if stage == STAGES[0] {
        let rim = RIM.to_radians();
        mark(ctx.scene, INFARCT_OEDEMA, &wall, wedge(half + rim, 1.0));
        mark(ctx.scene, INFARCT_ACUTE, &wall, wedge(half, depth));
    } else {
        mark(ctx.scene, INFARCT_CHRONIC, &wall, wedge(half, depth));
    }
    put(ctx.record, "stage", Rec::S(stage.into()));
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "artery", Rec::S(artery.into()));
    put(ctx.record, "transmurality", Rec::F(depth));
    put(ctx.record, "half_angle_deg", Rec::F(half.to_degrees()));
    Ok(())
}
