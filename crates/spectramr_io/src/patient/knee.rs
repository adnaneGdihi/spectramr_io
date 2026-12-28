//! The analytic knee: a sagittal slice through one femoral condyle. x is anterior (negative) to
//! posterior, y superior (negative) to inferior, z medial-lateral; the joint line is near y = 0.
//! The articular surfaces are circles, so each cartilage has one thickness.

use super::body::column as oval;
use super::detail::{self, LIGAMENTS, PATELLAR_CARTILAGE};
use super::draw::{Draws, Rec, Record, floats, put};
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::{Spec, ligament};

pub struct Knee {
    /// Centre and radius of the femoral bone surface.
    pub femur: [f64; 2],
    pub femur_radius: f64,
    pub femur_cartilage: f64,
    /// Centre and radius of the (concave) tibial bone surface.
    pub tibia: [f64; 2],
    pub tibia_radius: f64,
    pub tibia_cartilage: f64,
    /// Centre of the kneecap.
    pub patella: [f64; 2],
    pub meniscus: f64,
    /// Height of the slice through the middle of the first condyle, and that of this one from the nearer
    /// condyle's.
    pub condyle_z: f64,
    pub from_condyle: f64,
    /// The slice lies between the condyles.
    pub notch: bool,
}

pub fn disc(c: [f64; 2], r: f64) -> Con {
    Con::In {
        c: [c[0], c[1], 0.0],
        a: [r, r, 1e6],
        rot: 0.0,
    }
}

pub fn hole(c: [f64; 2], r: f64) -> Con {
    Con::Out {
        c: [c[0], c[1], 0.0],
        a: [r, r, 1e6],
        rot: 0.0,
    }
}

fn below(y: f64) -> Con {
    Con::Half {
        nx: 0.0,
        ny: -1.0,
        d: -y,
    }
}

/// `lo <= x <= hi`.
fn between(lo: f64, hi: f64) -> [Con; 2] {
    [
        Con::Half {
            nx: -1.0,
            ny: 0.0,
            d: -lo,
        },
        Con::Half {
            nx: 1.0,
            ny: 0.0,
            d: hi,
        },
    ]
}

/// With [`LIGAMENTS`] the reference slice is the one between the condyles, else the one through the first.
pub fn build(
    d: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    slice_z: f64,
    spec: &Spec,
) -> Knee {
    let whole = detail::has(spec, LIGAMENTS);
    let condyle_z = if whole { -ligament::CONDYLE } else { 0.0 };
    let z = if whole {
        slice_z.abs() + condyle_z
    } else {
        slice_z
    };
    let notch = whole && slice_z.abs() < ligament::NOTCH;
    let size = d.range(0.92, 1.08);
    let radius = 19.5 * size * d.range(0.95, 1.05) * (1.0 - (z / 40.0).powi(2)).sqrt();
    let c = [
        2.0 * size + d.range(-1.5, 1.5),
        -15.0 * size + d.range(-1.0, 1.0),
    ];
    let (tf, tt) = (d.range(1.4, 2.2), d.range(1.4, 2.2));
    let meniscus = d.range(0.85, 1.15);
    let fluid = d.range(0.5, 1.5);
    let soft = mask(&[FAT, MUSCLE]);
    let joint = mask(&[FAT, MUSCLE, FLUID]);

    // Limb: subcutaneous and infrapatellar fat, muscle behind the bones, patella in front.
    scene.paint(FAT, u32::MAX, vec![oval(0.0, 0.0, 39.0, 300.0)]);
    for (x, y, ax, ay) in [(20.0, -38.0, 15.0, 36.0), (21.0, 40.0, 13.0, 34.0)] {
        scene.paint(MUSCLE, mask(&[FAT]), vec![oval(x, y, ax, ay)]);
    }
    let patella = c[0] - radius - 9.0;
    scene.paint(BONE, soft, vec![oval(patella, c[1] - 5.0, 5.5, 14.0)]);
    scene.paint(
        MARROW,
        mask(&[BONE]),
        vec![oval(patella, c[1] - 5.0, 4.0, 12.5)],
    );
    // Femur: condyle and shaft.
    let shaft = |shrink: f64| {
        oval(
            c[0] - 3.0,
            c[1] - 36.0 * size,
            16.0 * size - shrink,
            38.0 * size - shrink,
        )
    };
    scene.paint(BONE, soft, vec![disc(c, radius)]);
    scene.paint(BONE, soft, vec![shaft(0.0)]);
    scene.paint(MARROW, mask(&[BONE]), vec![disc(c, radius - 1.5)]);
    scene.paint(MARROW, mask(&[BONE]), vec![shaft(1.5)]);
    // Joint fluid film and suprapatellar recess, then femoral cartilage.
    let low = c[1] - 0.2 * radius;
    scene.paint(
        FLUID,
        soft,
        vec![
            disc(c, radius + tf + 0.7 * fluid),
            hole(c, radius),
            below(c[1]),
        ],
    );
    scene.paint(
        FLUID,
        soft,
        vec![oval(
            c[0] - radius - 1.0,
            c[1] - 9.0,
            2.5 * fluid,
            9.0 * fluid,
        )],
    );
    scene.paint(
        CARTILAGE,
        joint,
        vec![disc(c, radius + tf), hole(c, radius), below(low)],
    );

    // Tibial plateau: concave, its top cartilage 0.6 mm below the femoral cartilage.
    let top = c[1] + radius + tf + 0.6 + tt;
    let rt = 2.3 * radius;
    let t = [c[0], top - rt];
    let upper = below(top - 14.0);
    // The plateau narrows downwards into the shaft.
    let body = |shrink: f64| oval(t[0], top, 24.0 - shrink, 62.0 - shrink);
    scene.paint(BONE, joint, vec![hole(t, rt), upper, body(0.0)]);
    scene.paint(
        MARROW,
        mask(&[BONE]),
        vec![hole(t, rt + 1.5), upper, body(1.5)],
    );
    let [l, r] = between(t[0] - 23.0, t[0] + 23.0);
    scene.paint(
        CARTILAGE,
        joint,
        vec![hole(t, rt - tt), disc(t, rt), upper, l, r],
    );

    // Meniscal horns: the wedge between the two cartilages, wider towards the rim.
    let horns = [(-21.0, -11.0), (10.0, 21.0)];
    for (lo, hi) in horns.into_iter().filter(|_| !notch) {
        let [l, r] = between(c[0] + lo * meniscus.min(1.0), c[0] + hi * meniscus.min(1.0));
        let cons = vec![
            hole(c, radius + tf + 0.2),
            disc(t, rt - tt),
            l,
            r,
            below(top - 10.0),
        ];
        scene.paint(MENISCUS, joint, cons);
    }

    put(record, "bone_size", Rec::F(size));
    put(record, "femur_centre_mm", floats(&c));
    put(record, "femur_radius_mm", Rec::F(radius));
    put(record, "tibia_centre_mm", floats(&t));
    put(record, "tibia_radius_mm", Rec::F(rt));
    put(record, "femur_cartilage_mm", Rec::F(tf));
    put(record, "tibia_cartilage_mm", Rec::F(tt));
    put(record, "meniscus_scale", Rec::F(meniscus));
    put(record, "fluid_scale", Rec::F(fluid));
    let knee = Knee {
        femur: c,
        femur_radius: radius,
        femur_cartilage: tf,
        tibia: t,
        tibia_radius: rt,
        tibia_cartilage: tt,
        patella: [patella, c[1] - 5.0],
        meniscus,
        condyle_z,
        from_condyle: z,
        notch,
    };
    if whole {
        ligament::notch(scene, record, &knee);
    }
    if detail::has(spec, PATELLAR_CARTILAGE) {
        ligament::patellar_cartilage(scene, record, spec.seed, &knee);
    }
    knee
}
