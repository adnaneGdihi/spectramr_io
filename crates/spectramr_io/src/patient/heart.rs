//! The analytic heart: a short-axis slice, so y runs from the anterior to the inferior wall and the
//! diaphragm and liver lie below. Contraction shrinks the cavities and thickens the walls at
//! constant myocardial volume; breathing carries the heart towards the feet, which in this oblique
//! plane is partly down and mostly through the slice. Blood does not flow.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Ctx, Phase};
use crate::core::error::{Error, Result};

pub struct Heart {
    /// Centre of the left ventricle and its radii at the drawn phase, mm.
    pub centre: [f64; 3],
    pub endo: f64,
    pub epi: f64,
}

/// Cavity radius at end-systole over end-diastole, and what the shorter ventricle adds to the
/// section of its wall.
const EJECTION: f64 = 0.64;
const SHORTENING: f64 = 0.136;
/// Half-length of the ventricle, mm.
const LENGTH: f64 = 46.0;
/// Share of the liver's excursion the heart follows, and its direction (y, z).
const FOLLOWS: f64 = 0.6;
const TILT: [f64; 2] = [0.5, -0.87];

/// Radius of the outer wall whose section is that of the diastolic one, grown by the shortening.
pub fn outer(endo: f64, diastole: (f64, f64), contraction: f64) -> f64 {
    let wall = diastole.1.powi(2) - diastole.0.powi(2);
    (endo * endo + wall * (1.0 + SHORTENING * contraction)).sqrt()
}

pub fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record, phase: Phase) -> Heart {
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
    let squeeze = 1.0 - 0.25 * phase.beat;
    let rv = [34.0 * right * squeeze, 33.0 * squeeze, LENGTH];
    let thick = 3.5 / squeeze;
    let soft = mask(&[FAT, LUNG, LIVER]);
    let shell = [rv[0] + thick, rv[1] + thick, rv[2] + thick];
    let hub = at(-28.0, -4.0);
    scene.paint(MYOCARDIUM, soft, vec![solid(hub, shell)]);
    scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![solid(hub, rv)]);
    let endo = rest * (1.0 + (EJECTION - 1.0) * phase.beat);
    let epi = outer(endo, (rest, rest + wall), phase.beat);
    let any = mask(&[FAT, LUNG, LIVER, BLOOD]);
    scene.paint(MYOCARDIUM, any, vec![solid(c, [epi, epi, LENGTH + wall])]);
    scene.paint(
        BLOOD,
        mask(&[MYOCARDIUM]),
        vec![solid(c, [endo, endo, LENGTH])],
    );
    for angle in [40.0f64, 140.0] {
        let (sn, cs) = angle.to_radians().sin_cos();
        let p = at(0.68 * endo * cs, 0.68 * endo * sn);
        scene.paint(MYOCARDIUM, mask(&[BLOOD]), vec![solid(p, [4.5, 4.5, 25.0])]);
    }
    // Descending aorta, spine and canal.
    scene.paint(BLOOD, chest, vec![column(24.0, 56.0, 11.0, 11.0)]);
    spine(scene, 72.0 * size);

    put(record, "body_size", Rec::F(size));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "lv_centre_mm", floats(&c));
    put(record, "lv_radii_mm", floats(&[endo, epi]));
    Heart {
        centre: c,
        endo,
        epi,
    }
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

/// A wedge of the left ventricle's wall that starts at the cavity: with oedema over its full
/// thickness and beyond its edges when acute, a scar when chronic. The wall still contracts, and a
/// scar does not thin it.
pub fn infarct(ctx: &mut Ctx) -> Result<()> {
    let Anat::Heart(h) = ctx.anat else {
        return Err(Error::Runtime("patient_twin: infarct needs a heart".into()));
    };
    let severity = ctx.severity(0.25, 1.0);
    let stage = match &ctx.spec.stage {
        Some(s) => s.as_str(),
        None => STAGES[ctx.draws.below(STAGES.len())],
    };
    let (artery, degrees) = ARTERIES[ctx.draws.below(ARTERIES.len())];
    let mid = (degrees + ctx.draws.range(-15.0, 15.0)).to_radians();
    let half = (22.0 + 33.0 * severity).to_radians();
    let depth = 0.5 + 0.5 * severity;
    let c = h.centre;
    let wedge = |half: f64, share: f64| {
        let r = h.endo + share * (h.epi - h.endo) + 0.01;
        let [p, q] = sector([c[0], c[1]], mid, half);
        vec![solid(c, [r, r, 30.0 * r / h.epi]), p, q]
    };
    let wall = [MYOCARDIUM];
    if stage == STAGES[0] {
        let rim = 12.0f64.to_radians();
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
