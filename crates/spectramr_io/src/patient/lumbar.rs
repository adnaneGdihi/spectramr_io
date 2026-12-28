//! The analytic lumbar spine: a sagittal slice in the middle. x runs from anterior (negative) to
//! posterior, y from superior (negative) to inferior and z to the side. The vertebrae follow one
//! curve; T11 to S2 are drawn.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::organs::*;
use super::shape::{ANY, Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

/// A place on the curve of the spine: its centre and the angle of the plane of the endplates.
#[derive(Clone, Copy)]
struct Place {
    at: [f64; 2],
    rot: f64,
}

impl Place {
    /// `along` mm towards posterior and `down` mm towards inferior from here.
    fn step(&self, along: f64, down: f64) -> [f64; 2] {
        let (sn, cs) = self.rot.sin_cos();
        [
            self.at[0] + along * cs - down * sn,
            self.at[1] + along * sn + down * cs,
        ]
    }

    /// The slab of `half` mm above and below.
    fn slab(&self, half: f64) -> [Con; 2] {
        let (sn, cs) = self.rot.sin_cos();
        let mid = -sn * self.at[0] + cs * self.at[1];
        [1.0, -1.0].map(|s| Con::Half {
            nx: -s * sn,
            ny: s * cs,
            d: s * mid + half,
        })
    }

    /// An ellipsoid turned with the endplates, `along` mm posterior and `z` mm beside.
    fn solid(&self, along: f64, down: f64, z: f64, a: [f64; 3]) -> Con {
        let [x, y] = self.step(along, down);
        Con::In {
            c: [x, y, z],
            a,
            rot: self.rot,
        }
    }
}

pub struct Disc {
    place: Place,
    half: f64,
    name: &'static str,
}

pub struct Lumbar {
    pub discs: Vec<Disc>,
    /// Half the depth of a vertebral body, mm.
    pub depth: f64,
}

const LEVELS: [&str; 9] = ["T11", "T12", "L1", "L2", "L3", "L4", "L5", "S1", "S2"];
/// Index of L3, at the middle of the slice.
const MIDDLE: f64 = 4.0;
/// The discs from the lowest up, in the order in which they wear.
const LUMBAR: [&str; 5] = ["L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2"];
const DISCS: [&str; 7] = [
    "T11/T12", "T12/L1", "L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1",
];

pub fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record) -> Lumbar {
    let size = dr.range(0.94, 1.06);
    let fat = dr.range(10.0, 24.0);
    let body = dr.range(26.0, 29.0) * size;
    let disc = dr.range(9.0, 11.5) * size;
    let sway = dr.range(10.0, 22.0);
    let depth = dr.range(16.0, 18.5) * size;
    let canal = dr.range(7.0, 9.0);
    let conus = dr.range(-8.0, 12.0);

    // The trunk is an ellipse in the axial plane, without ends.
    let trunk = |d: f64| solid([-30.0, 0.0, 0.0], [110.0 - d, 1e6, 165.0 * size - d]);
    scene.paint(FAT, ANY, vec![trunk(0.0)]);
    let fat_only = mask(&[FAT]);
    scene.paint(MUSCLE, fat_only, vec![trunk(fat)]);
    let cavity = [-52.0, 0.0, 0.0];
    scene.paint(
        FAT,
        mask(&[MUSCLE]),
        vec![solid(cavity, [74.0 - fat, 1e6, 140.0 - fat])],
    );
    for (y, x) in [
        (-105.0, -88.0),
        (-40.0, -84.0),
        (30.0, -90.0),
        (100.0, -82.0),
    ] {
        let gut = solid([x, y, 5.0], [20.0, 27.0, 60.0]);
        scene.paint(BOWEL, fat_only, vec![trunk(fat + 8.0), gut]);
    }
    for z in [-46.0, 46.0] {
        scene.paint(
            MUSCLE,
            fat_only,
            vec![solid([4.0, 0.0, z], [24.0, 1e6, 21.0])],
        );
    }

    let pitch = body + disc;
    let place = |level: f64| {
        let y = (level - MIDDLE) * pitch;
        let t = y / (3.0 * pitch);
        Place {
            at: [-12.0 + sway * t * t, y],
            rot: -(2.0 * sway * t / (3.0 * pitch)).atan(),
        }
    };
    // Great vessels in front of the bodies, on either side of the middle.
    for (z, r) in [(13.0, 9.0), (-13.0, 10.0)] {
        scene.paint(BLOOD, fat_only, vec![solid([-46.0, 0.0, z], [r, 1e6, r])]);
    }
    let soft = mask(&[FAT, MUSCLE, BLOOD]);
    let in_bone = mask(&[BONE]);
    let mut discs = Vec::new();
    for i in 0..LEVELS.len() {
        // S2 is fused to S1.
        let level = if i == 8 {
            7.0 + 0.97 * body / pitch
        } else {
            i as f64
        };
        let p = place(level);
        let of = |rim: f64| {
            let [up, low] = p.slab(body / 2.0 - rim);
            let a = [depth - rim, 90.0, 23.0 * size - rim];
            vec![p.solid(0.0, 0.0, 0.0, a), up, low]
        };
        scene.paint(BONE, soft, of(0.0));
        scene.paint(VERTEBRAL, in_bone, of(1.0));
        if let Some(&name) = DISCS.get(i) {
            let q = place(i as f64 + 0.5);
            let [up, low] = q.slab(disc / 2.0 + 0.3);
            let ring = q.solid(0.0, 0.0, 0.0, [depth + 0.5, 90.0, 23.5 * size]);
            scene.paint(ANNULUS, soft, vec![ring, up, low]);
            let core = q.solid(1.0, 0.0, 0.0, [0.62 * depth, 0.44 * disc, 14.0 * size]);
            scene.paint(NUCLEUS, mask(&[ANNULUS]), vec![core]);
            discs.push(Disc {
                place: q,
                half: disc / 2.0,
                name,
            });
        }
    }
    let end = place(2.0).step(0.0, conus)[1];
    let back = depth + 1.5 + canal;
    for i in 0..LEVELS.len() {
        let p = place(i as f64);
        // The canal with its fat, the dural sac, and the cord down to the conus or the roots below.
        let tube = |along: f64, a: f64, b: f64| {
            let [up, low] = p.slab(pitch / 2.0 + 0.5);
            vec![p.solid(along, 0.0, 0.0, [a, 1e6, b]), up, low]
        };
        // The sac ends at S2.
        if i + 1 < LEVELS.len() {
            scene.paint(CSF, soft, tube(back, canal, 9.0));
        }
        let stops = Con::Half {
            nx: 0.0,
            ny: 1.0,
            d: end,
        };
        let taper = (1.0 - ((p.at[1] + pitch / 2.0 - end + 30.0) / 60.0).clamp(0.0, 0.6)).max(0.4);
        for (tissue, over, a, b) in [
            (CORD_WHITE, CSF, 4.2, 5.0),
            (CORD_GREY, CORD_WHITE, 1.5, 2.6),
        ] {
            let mut cord = tube(back - 0.5, a * taper, b * taper);
            cord.push(stops);
            scene.paint(tissue, mask(&[over]), cord);
        }
        let below = Con::Half {
            nx: 0.0,
            ny: -1.0,
            d: -end,
        };
        for (along, half) in [(0.25, 0.7), (0.55, 0.9)] {
            let mut roots = tube(back + along * canal, half, 5.0);
            roots.push(below);
            scene.paint(CORD_WHITE, mask(&[CSF]), roots);
        }
        // Pedicles and joints beside the canal, the spinous process behind it.
        let behind = depth + 3.0 + 2.0 * canal;
        let parts = [
            (behind + 14.0, 7.0, 0.0, [15.0, 8.0, 3.8]),
            (behind + 4.0, 5.0, 14.0, [8.0, 14.0, 6.0]),
            (behind + 4.0, 5.0, -14.0, [8.0, 14.0, 6.0]),
            (depth + 6.0, -4.0, 14.0, [10.0, 6.5, 4.5]),
            (depth + 6.0, -4.0, -14.0, [10.0, 6.5, 4.5]),
        ];
        for (along, down, z, semi) in parts {
            let [x, y] = p.step(along, down);
            cased(scene, soft, VERTEBRAL, [x, y, z], semi, 1.2, p.rot);
        }
    }

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "vertebra_height_mm", Rec::F(body));
    put(record, "disc_height_mm", Rec::F(disc));
    put(record, "canal_depth_mm", Rec::F(2.0 * canal));
    put(record, "conus_y_mm", Rec::F(end));
    let mut centres = Record::new();
    for d in &discs {
        put(&mut centres, d.name, floats(&d.place.at));
    }
    put(record, "disc_centres_mm", Rec::M(centres));
    Lumbar { discs, depth }
}

fn spine<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Lumbar> {
    match ctx.anat {
        Anat::Lumbar(l) => Ok(l),
        _ => Err(Error::Runtime(format!(
            "patient_twin: {name} needs a lumbar spine"
        ))),
    }
}

/// The disc called `name`.
fn disc<'a>(l: &'a Lumbar, name: &str) -> &'a Disc {
    let found = l.discs.iter().find(|d| d.name == name);
    found.expect("a lumbar disc is drawn")
}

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
        let d = disc(l, name);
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
    let d = disc(l, LUMBAR[ctx.draws.below(2)]);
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
