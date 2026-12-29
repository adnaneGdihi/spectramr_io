//! Diseases of the discs, the vertebrae and the canal of the lumbar spine: a wedge fracture, metastases, Modic changes beside a
//! disc, a narrow canal and a vertebra that has slipped. Sizes and places are assumptions.

use super::Ctx;
use super::body::mark;
use super::diseases::Part;
use super::draw::{Rec, Record, floats, put};
use super::late::{BONE_METASTASIS, FRACTURE, MODIC, STENOSIS};
use super::lumbar::spine;
use super::organs::*;
use super::shape::{Con, mask};
use super::tissue::*;
use crate::core::error::Result;
use std::f64::consts::TAU;

pub(super) const MODIC_TYPES: [&str; 3] = ["type_1", "type_2", "type_3"];
/// The bodies that break, the most frequent first.
const BROKEN: [&str; 3] = ["L1", "T12", "L2"];
/// The bodies that hold metastases, in the order they appear.
const SEEDED: [&str; 5] = ["L3", "L1", "L5", "T12", "L4"];

/// The discs from the lowest up, in the order in which they wear.
const LUMBAR: [&str; 5] = ["L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2"];

/// One to four of the lower discs lose the T2 of their nucleus; they keep their height.
pub fn degeneration(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "disc_degeneration")?;
    let severity = ctx.severity(0.1, 1.0);
    let first = ctx.draws.below(2);
    let count = 1 + (3.0 * severity).round() as usize;
    let mut order = LUMBAR;
    order.swap(0, first);
    let state = if severity < 0.5 {
        DISC_EARLY
    } else {
        DISC_ADVANCED
    };
    let mut names = Vec::new();
    for name in &order[..count] {
        let d = l.disc(name);
        let all = d.place.solid(0.0, 0.0, 0.0, [l.depth, d.half, 30.0]);
        mark(ctx.scene, state, &[NUCLEUS], vec![all]);
        names.push(Rec::S((*name).into()));
    }
    let grade = if severity < 0.5 {
        "II to III"
    } else {
        "IV to V"
    };
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "discs", Rec::L(names));
    put(ctx.record, "pfirrmann_grade", Rec::S(grade.into()));
    Ok(())
}

/// Disc tissue that has left L4/L5 or L5/S1 towards the canal, near the middle.
pub fn herniation(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "disc_herniation")?;
    let severity = ctx.severity(0.1, 1.0);
    let d = l.disc(LUMBAR[ctx.draws.below(2)]);
    let (z, down) = (ctx.draws.range(-4.0, 4.0), ctx.draws.range(-1.0, 3.0));
    // It starts 2 mm inside the ring.
    let reach = 3.0 + 7.0 * severity;
    let a = [
        (reach + 2.0) / 2.0,
        d.half * (0.7 + 0.5 * severity),
        6.0 + 4.0 * severity,
    ];
    let along = l.depth - 2.0 + a[0];
    let over = [ANNULUS, FAT, CSF, CORD_WHITE];
    mark(
        ctx.scene,
        HERNIATION,
        &over,
        vec![d.place.solid(along, down, z, a)],
    );
    let [x, y] = d.place.step(along, down);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "disc", Rec::S(d.name.into()));
    put(ctx.record, "protrusion_mm", Rec::F(reach));
    put(ctx.record, "centre_mm", floats(&[x, y, z]));
    Ok(())
}

/// The front of one body has lost height: a plane that falls to the front cuts it, with a dense line and oedema
/// under it. The disc above fills the gap, and the spine above keeps its place.
pub(super) fn fracture(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "vertebral_fracture")?;
    let severity = ctx.severity(0.1, 1.0);
    let name = BROKEN[ctx.draws.below(3)];
    let b = l.body(name);
    let lost = 0.2 + 0.45 * severity;
    // From the upper edge at the back to the lost height at the front.
    let tilt = (lost * l.height / (2.0 * l.depth)).atan();
    let edge = b.step(l.depth, -l.height / 2.0);
    let cut = |down: f64| {
        let (sn, cs) = (b.rot - tilt).sin_cos();
        Con::Half {
            nx: -sn,
            ny: cs,
            d: -sn * edge[0] + cs * edge[1] + down,
        }
    };
    let [up, low] = b.slab(l.height / 2.0);
    let whole = b.solid(0.0, 0.0, 0.0, [l.depth + 0.1, 90.0, l.width + 0.1]);
    let bony = mask(&[BONE, VERTEBRAL]);
    ctx.scene.paint(BONE, bony, vec![whole, up, low, cut(1.4)]);
    ctx.scene
        .paint(ANNULUS, mask(&[BONE]), vec![whole, up, low, cut(0.0)]);
    let deep = l.height * (0.35 + 0.65 * severity);
    mark(
        ctx.scene,
        FRACTURE,
        &[VERTEBRAL],
        vec![whole, up, low, cut(deep)],
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "vertebra", Rec::S(name.into()));
    put(ctx.record, "height_lost", Rec::F(lost));
    put(ctx.record, "centre_mm", floats(&[b.at[0], b.at[1], 0.0]));
    Ok(())
}

/// Round deposits in one to five bodies, the first on the reference slice.
pub(super) fn metastasis(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "vertebral_metastasis")?;
    let severity = ctx.severity(0.1, 1.0);
    let count = 1 + (4.0 * severity).round() as usize;
    let mut rows = Vec::new();
    for (i, name) in SEEDED.iter().enumerate() {
        let r = ctx.draws.range(0.7, 1.0) * (5.0 + 8.0 * severity);
        let along = ctx.draws.range(-0.4, 0.6) * l.depth;
        let down = ctx.draws.range(-0.2, 0.2) * l.height;
        let beside = ctx.draws.range(-0.5, 0.5) * l.width;
        let phase = ctx.draws.range(0.0, TAU);
        if i >= count {
            continue;
        }
        let b = l.body(name);
        let [x, y] = b.step(along, down);
        let c = [x, y, if i == 0 { 0.0 } else { beside }];
        let blob = Con::Folded {
            c,
            a: [r; 3],
            depth: 0.12,
            count: 5.0,
            phase,
            sharp: 1.0,
        };
        mark(ctx.scene, BONE_METASTASIS, &[VERTEBRAL], vec![blob]);
        let mut row = Record::new();
        put(&mut row, "vertebra", Rec::S((*name).into()));
        put(&mut row, "centre_mm", floats(&c));
        put(&mut row, "diameter_mm", Rec::F(2.0 * r));
        rows.push(Rec::M(row));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "lesions", Rec::L(rows));
    Ok(())
}

/// The marrow on both sides of a worn disc: water, fat or dense bone.
pub(super) fn modic(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "modic_change")?;
    let severity = ctx.severity(0.1, 1.0);
    let drawn = ctx.draws.below(3);
    let given = ctx.spec.stage.as_ref();
    let kind = given.and_then(|s| MODIC_TYPES.iter().position(|k| k == s));
    let kind = kind.unwrap_or(drawn);
    let name = ["L4/L5", "L5/S1"][ctx.draws.below(2)];
    let d = l.disc(name);
    let high = d.half + 3.0 + 10.0 * severity;
    let along = ctx.draws.range(-0.3, 0.1) * l.depth;
    let zone = d.place.solid(
        along,
        0.0,
        0.0,
        [l.depth * (0.7 + 0.4 * severity), high, l.width],
    );
    mark(ctx.scene, MODIC + kind as u8, &[VERTEBRAL], vec![zone]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "stage", Rec::S(MODIC_TYPES[kind].into()));
    put(ctx.record, "disc", Rec::S(name.into()));
    put(ctx.record, "height_mm", Rec::F(high - d.half));
    Ok(())
}

/// Thick ligament from behind and beside narrows the sac at one disc; the roots run on through it.
pub(super) fn stenosis(ctx: &mut Ctx) -> Result<()> {
    let l = spine(ctx, "spinal_stenosis")?;
    let severity = ctx.severity(0.1, 1.0);
    let name = ["L4/L5", "L3/L4"][ctx.draws.below(2)];
    let d = l.disc(name);
    let left = 1.0 - (0.25 + 0.5 * severity);
    let [half, wide] = l.sac;
    let free = [half * left, wide * (0.4 + 0.6 * left)];
    // What is left of the sac lies against the disc.
    let front = l.back - half + free[0];
    let long = d.half + 5.0;
    let ring = d
        .place
        .solid(l.back, 0.0, 0.0, [half + 1.5, long, wide + 1.5]);
    let [x, y] = d.place.step(front, 0.0);
    let through = Con::Out {
        c: [x, y, 0.0],
        a: [free[0], 1e6, free[1]],
        rot: d.place.rot,
    };
    let over = [CSF, CORD_WHITE, FAT];
    mark(ctx.scene, STENOSIS, &over, vec![ring, through]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "disc", Rec::S(name.into()));
    put(ctx.record, "canal_depth_mm", Rec::F(2.0 * free[0]));
    put(
        ctx.record,
        "canal_area_left",
        Rec::F(free[0] * free[1] / (half * wide)),
    );
    Ok(())
}

/// How far a vertebra has slipped forward over the one below, and the first level that stays.
#[derive(Clone, Copy, Debug, Default)]
pub struct Slip {
    pub mm: f64,
    pub from: f64,
}

impl Slip {
    /// How far a body (a whole `level`) or the disc under it (half more) has gone forward.
    pub fn at(&self, level: f64) -> f64 {
        self.mm * (self.from - level).clamp(0.0, 1.0)
    }
}

/// L4 over L5: up to half of the depth of a body.
pub(super) fn slip(p: &Part) -> Slip {
    let severity = super::before::severity(&p.spec, &mut p.draws());
    Slip {
        mm: 4.0 + 12.0 * severity,
        from: 6.0,
    }
}
