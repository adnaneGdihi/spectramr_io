//! The analytic shoulder: an oblique coronal slice through the supraspinatus. x runs from medial
//! (negative) to lateral, y from superior (negative) to inferior and z from the back to the front. The
//! head of the humerus is a ball, and the tendons of the cuff are one cap of it.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::sector;
use super::organs::*;
use super::shape::{ANY, Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

pub struct Shoulder {
    /// Centre of the head of the humerus.
    pub head: [f64; 3],
    /// Inner radius and thickness of the cuff.
    pub cuff: [f64; 2],
    /// The middle of the upper labrum.
    pub labrum: [f64; 3],
}

pub(super) fn ball(c: [f64; 3], r: f64) -> Con {
    solid(c, [r; 3])
}

pub fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record) -> Shoulder {
    let size = dr.range(0.93, 1.07);
    let fat = dr.range(5.0, 14.0);
    let radius = dr.range(22.0, 25.0) * size;
    let layer = dr.range(1.2, 2.0);
    let tendon = dr.range(4.5, 6.0);
    let head = [12.0, -4.0, 0.0];

    // The torso and the upper arm, muscle under fat.
    let body = |d: f64| {
        solid(
            [-46.0, 46.0, 0.0],
            [106.0 + fat - d, 98.0 + fat - d, 75.0 - d],
        )
    };
    scene.paint(FAT, ANY, vec![body(0.0)]);
    let fat_only = mask(&[FAT]);
    scene.paint(MUSCLE, fat_only, vec![body(fat)]);
    let muscle = mask(&[MUSCLE]);
    scene.paint(
        LUNG,
        muscle,
        vec![solid([-104.0, 78.0, 0.0], [48.0, 76.0, 55.0])],
    );
    // Fat around the joint, under the deltoid and in the armpit.
    let around = [40.0 * size, 40.0 * size, 42.0];
    scene.paint(FAT, muscle, vec![body(fat + 12.0), solid(head, around)]);
    scene.paint(
        FAT,
        muscle,
        vec![solid([-24.0, 46.0, 0.0], [16.0, 24.0, 40.0])],
    );
    let soft = mask(&[FAT, MUSCLE]);
    // Supraspinatus in its bed above the scapula, with fat round it.
    let bed = |d: f64| Con::In {
        c: [-42.0 * size, -24.0, 0.0],
        a: [40.0 - d, 13.0 - d, 17.0 - d],
        rot: -0.12,
    };
    scene.paint(FAT, soft, vec![body(fat), bed(0.0)]);
    scene.paint(MUSCLE, fat_only, vec![bed(2.5)]);

    let cartilage = radius + layer;
    // Scapula with the hollow glenoid, whose cartilage lies 1 mm from that of the head.
    let hollow = |r: f64| Con::Out {
        c: head,
        a: [r; 3],
        rot: 0.0,
    };
    let gap = cartilage + 1.0;
    let neck = |d: f64| solid([-38.0 * size, 2.0, 0.0], [28.0 - d, 16.0 - d, 13.0 - d]);
    scene.paint(BONE, soft, vec![neck(0.0), hollow(gap + layer)]);
    scene.paint(
        VERTEBRAL,
        mask(&[BONE]),
        vec![neck(1.3), hollow(gap + layer + 1.3)],
    );
    let [up, low] = sector([head[0], head[1]], std::f64::consts::PI, 0.62);
    let facing = |inner: f64, outer: f64| vec![ball(head, outer), hollow(inner), up, low];
    scene.paint(CARTILAGE, soft, facing(gap, gap + layer));
    scene.paint(FLUID, soft, facing(cartilage, gap));
    // Above and below the glenoid.
    let labrum = |y: f64| {
        let angle = std::f64::consts::PI + y * 0.72;
        let r = gap + 2.0;
        [head[0] + r * angle.cos(), head[1] + r * angle.sin(), 0.0]
    };
    for y in [-1.0, 1.0] {
        scene.paint(
            MENISCUS,
            mask(&[FAT, MUSCLE, FLUID]),
            vec![solid(labrum(y), [3.0, 3.6, 13.0])],
        );
    }
    let pouch = [head[0] - 9.0, head[1] + radius + 4.0, 0.0];
    scene.paint(FLUID, fat_only, vec![solid(pouch, [6.0, 3.0, 9.0])]);

    // Cuff, cartilage and bone of the head, the shaft with its fatty marrow.
    let cap = Con::Half {
        nx: 0.35,
        ny: 1.0,
        d: 0.35 * head[0] + head[1] - 2.0,
    };
    let inner = cartilage + 0.3;
    let medial = Con::Half {
        nx: -1.0,
        ny: 0.0,
        d: 0.75 * radius - head[0],
    };
    let shell = vec![ball(head, inner + tendon), hollow(inner), cap, medial];
    scene.paint(TENDON, mask(&[FAT, MUSCLE, FLUID, MENISCUS]), shell);
    let covered = Con::Half {
        nx: 1.0,
        ny: 0.55,
        d: head[0] + 0.55 * head[1] + 0.35 * radius,
    };
    let rest = mask(&[FAT, MUSCLE]);
    scene.paint(
        CARTILAGE,
        rest,
        vec![ball(head, cartilage), hollow(radius), covered],
    );
    let shaft = [head[0] + 7.0, head[1] + 62.0, 0.0];
    let marrow = mask(&[BONE]);
    scene.paint(
        BONE,
        soft,
        vec![solid(shaft, [12.0 * size, 66.0, 12.0 * size])],
    );
    // The greater tuberosity reaches out to where the tendon ends.
    let knob = |d: f64| {
        solid(
            [head[0] + 11.0, head[1] + 4.0, 0.0],
            [17.0 - d, 17.0 - d, 16.0 - d],
        )
    };
    let beside = rest | mask(&[FLUID]);
    scene.paint(BONE, beside, vec![knob(0.0)]);
    scene.paint(BONE, beside | mask(&[CARTILAGE]), vec![ball(head, radius)]);
    scene.paint(
        MARROW,
        marrow,
        vec![solid(shaft, [8.5 * size, 62.0, 8.5 * size])],
    );
    scene.paint(MARROW, marrow, vec![knob(1.3)]);
    scene.paint(MARROW, marrow, vec![ball(head, radius - 1.3)]);

    // Acromion and the end of the clavicle.
    let roof = head[1] - inner - tendon - 9.0;
    cased(
        scene,
        soft,
        MARROW,
        [head[0] + 2.0, roof, -4.0],
        [17.0, 5.0, 14.0],
        1.3,
        0.12,
    );
    cased(
        scene,
        soft,
        MARROW,
        [head[0] - 34.0, roof - 1.0, 2.0],
        [15.0, 5.5, 8.0],
        1.3,
        0.05,
    );

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "head_centre_mm", floats(&head));
    put(record, "head_radius_mm", Rec::F(radius));
    put(record, "cartilage_mm", Rec::F(layer));
    put(record, "cuff_mm", Rec::F(tendon));
    Shoulder {
        head,
        cuff: [inner, tendon],
        labrum: labrum(1.0),
    }
}

/// A hole in the supraspinatus near its end on the humerus, filled with fluid: from the joint through a
/// part of the tendon, and through all of it from a severity of 0.5 on. The tendon does not retract.
pub fn tear(ctx: &mut Ctx) -> Result<()> {
    let Anat::Shoulder(s) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: cuff_tear needs a shoulder".into(),
        ));
    };
    let severity = ctx.severity(0.1, 1.0);
    let depth = (0.3 + 1.4 * severity).min(1.0);
    let width = 6.0 + 22.0 * severity;
    let angle = -ctx.draws.range(48.0, 66.0f64).to_radians();
    let [inner, thick] = s.cuff;
    let r = inner + 0.5 * thick;
    let (sn, cs) = angle.sin_cos();
    let c = [s.head[0] + r * cs, s.head[1] + r * sn, s.head[2]];
    let reach = ball(s.head, inner + depth * thick + 0.01);
    let hole = solid(c, [width / 2.0, width / 2.0, 0.7 * width]);
    mark(ctx.scene, CUFF_TEAR, &[TENDON], vec![hole, reach]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "depth", Rec::F(depth));
    put(ctx.record, "width_mm", Rec::F(width));
    put(ctx.record, "centre_mm", floats(&c));
    let kind = if depth < 1.0 {
        "partial"
    } else {
        "full thickness"
    };
    put(ctx.record, "tear", Rec::S(kind.into()));
    Ok(())
}
