//! The notch between the condyles of a knee with its cruciate ligaments, the tendons of the kneecap and the
//! cartilage behind it, and the tears of a ligament and a meniscus. The condyles then lie
//! [`CONDYLE`] mm to either side of the reference slice. Shapes and sizes are assumptions.

use super::body::{column, mark, outside};
use super::brain::{Ell, ell};
use super::detail;
use super::draw::{Draws, Rec, Record, put};
use super::knee::{Knee, disc};
use super::shape::{Con, Scene, mask};
use super::structure::{LIGAMENT, LIGAMENT_TORN, MENISCUS_TORN};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

/// Distance of the middle of a condyle from that of the notch, and half the width of the notch, mm.
pub const CONDYLE: f64 = 24.0;
pub const NOTCH: f64 = 9.0;
/// Half the extent of a cruciate ligament across the slices.
const ACROSS: f64 = 5.5;
const SOFT: [u8; 3] = [FAT, MUSCLE, FLUID];

/// A band from `p` to `q`, `half` thick and `ACROSS` wide, as an ellipsoid a little longer than it.
fn band(p: [f64; 2], q: [f64; 2], half: f64) -> Ell {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let long = 0.55 * dx.hypot(dy);
    let middle = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
    let turn = dy.atan2(dx).to_degrees();
    ell(middle[0], middle[1], 0.0, [long, half, ACROSS], turn)
}

/// Height of the tibial bone at `x`.
fn plateau(k: &Knee, x: f64) -> f64 {
    k.tibia[1]
        + (k.tibia_radius.powi(2) - (x - k.tibia[0]).powi(2))
            .max(0.0)
            .sqrt()
}

fn anterior_cruciate(k: &Knee) -> Ell {
    let x = k.femur[0] - 8.0;
    band(
        [k.femur[0] + 8.0, k.femur[1] - 5.0],
        [x, plateau(k, x)],
        3.2,
    )
}

/// Cuts the notch into a slice between the condyles and draws what runs through it.
pub(super) fn notch(scene: &mut Scene, record: &mut Record, k: &Knee) {
    let [x, y] = k.femur;
    // Its roof rises backwards at 45 degrees.
    let roof = |d: f64| Con::Half {
        nx: -std::f64::consts::FRAC_1_SQRT_2,
        ny: -std::f64::consts::FRAC_1_SQRT_2,
        d: -(x + y) * std::f64::consts::FRAC_1_SQRT_2 + d,
    };
    let femur = disc(k.femur, k.femur_radius + k.femur_cartilage + 0.3);
    if k.notch {
        let cut = mask(&[BONE, MARROW, CARTILAGE, FLUID]);
        scene.paint(BONE, cut, vec![femur, roof(1.5)]);
        scene.paint(FAT, cut, vec![femur, roof(0.0)]);
        let film = disc(k.femur, k.femur_radius - 6.0);
        scene.paint(FLUID, mask(&[FAT]), vec![film, roof(-2.0)]);
    }
    let soft = mask(&SOFT);
    let back = k.femur[0] + 21.0;
    let bend = [x + 11.0, y + 7.0];
    for part in [
        band([x - 3.0, y + 5.0], bend, 4.0),
        band(bend, [back, plateau(k, back) + 5.0], 3.6),
        anterior_cruciate(k),
    ] {
        scene.paint(LIGAMENT, soft, vec![part.inside()]);
    }
    // Quadriceps and patellar tendon, above and below the kneecap.
    for (dy, half) in [(-32.0, 19.0), (30.0, 21.0)] {
        let tendon = ell(
            k.patella[0] - 1.0,
            k.patella[1] + dy,
            0.0,
            [2.4, half, 14.0],
            0.0,
        );
        scene.paint(LIGAMENT, soft, vec![tendon.inside()]);
    }
    put(record, "notch_in_slice", yes(k.notch));
}

pub(super) fn patellar_cartilage(scene: &mut Scene, record: &mut Record, seed: u64, k: &Knee) {
    let thick = Draws::own(seed, detail::DRAWS).range(2.0, 3.0);
    let [x, y] = k.patella;
    let edge = |ny: f64| Con::Half {
        nx: 0.0,
        ny,
        d: ny * y + 10.0,
    };
    let band = vec![
        column(x + thick, y, 5.5, 14.0),
        outside([x, y, 0.0], [5.5, 14.0, 1e6]),
        edge(1.0),
        edge(-1.0),
    ];
    scene.paint(CARTILAGE, mask(&SOFT), band);
    put(record, "patellar_cartilage_mm", Rec::F(thick));
}

fn yes(v: bool) -> Rec {
    Rec::S(if v { "yes" } else { "no" }.into())
}

fn knee<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Knee> {
    match ctx.anat {
        Anat::Knee(k) => Ok(k),
        _ => Err(Error::Runtime(format!("patient_twin: {name} needs a knee"))),
    }
}

pub const TEARS: [&str; 2] = ["partial", "complete"];

/// A tear of the anterior cruciate ligament: a gap with fluid, through its whole thickness when complete.
pub(super) fn tear(ctx: &mut Ctx) -> Result<()> {
    let k = knee(ctx, "ligament_tear")?;
    let severity = ctx.severity(0.2, 1.0);
    let where_ = ctx.draws.range(-0.25, 0.15);
    let complete = match &ctx.spec.stage {
        Some(s) => s == TEARS[1],
        None => severity >= 0.6,
    };
    let (gap, share) = (3.0 + 7.0 * severity, if complete { 1.0 } else { severity });
    let l = anterior_cruciate(k);
    let (sn, cs) = l.rot.sin_cos();
    let (along, across) = (cs * l.c[0] + sn * l.c[1], cs * l.c[1] - sn * l.c[0]);
    let half = |nx: f64, ny: f64, d: f64| Con::Half { nx, ny, d };
    let middle = along + where_ * l.a[0];
    let cons = vec![
        l.inside(),
        half(cs, sn, middle + 0.5 * gap),
        half(-cs, -sn, 0.5 * gap - middle),
        half(-sn, cs, across + l.a[1] * (2.0 * share - 1.0)),
    ];
    mark(ctx.scene, LIGAMENT_TORN, &[LIGAMENT], cons);
    let stage = TEARS[usize::from(complete)];
    put(ctx.record, "stage", Rec::S(stage.into()));
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "ligament", Rec::S("anterior_cruciate".into()));
    put(ctx.record, "gap_mm", Rec::F(gap));
    put(ctx.record, "torn_share", Rec::F(share));
    put(ctx.record, "in_slice", yes(ctx.z.abs() < ACROSS));
    Ok(())
}

pub const CLEFTS: [&str; 2] = ["horizontal", "vertical"];

/// A cleft with fluid in the posterior horn of the meniscus of the first condyle.
pub(super) fn meniscus(ctx: &mut Ctx) -> Result<()> {
    let k = knee(ctx, "meniscus_tear")?;
    let severity = ctx.severity(0.2, 1.0);
    let drawn = ctx.draws.below(CLEFTS.len());
    let tilt = ctx.draws.range(-10.0, 10.0);
    let kind = match &ctx.spec.stage {
        Some(s) => CLEFTS.iter().position(|c| c == s).unwrap_or(drawn),
        None => drawn,
    };
    let x = k.femur[0] + 15.5 * k.meniscus.min(1.0);
    let off = (x - k.femur[0]).powi(2);
    let upper = k.femur[1] + ((k.femur_radius + k.femur_cartilage).powi(2) - off).sqrt();
    let lower = plateau(k, x) - k.tibia_cartilage;
    // The cleft of a tilt of 75 degrees meets both surfaces.
    let (long, turn) = [(3.0 + 3.0 * severity, tilt), (4.0, 75.0 + tilt)][kind];
    let (half, reach) = (0.5 + 0.35 * severity, 5.0 + 8.0 * severity);
    let mut cleft = ell(x, 0.5 * (upper + lower), 0.0, [long, half, reach], turn);
    cleft.c[2] = k.condyle_z;
    mark(ctx.scene, MENISCUS_TORN, &[MENISCUS], vec![cleft.inside()]);
    put(ctx.record, "stage", Rec::S(CLEFTS[kind].into()));
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "horn", Rec::S("posterior".into()));
    put(ctx.record, "cleft_mm", Rec::F(2.0 * half));
    let cut = (ctx.z - k.condyle_z).abs() < reach;
    put(ctx.record, "in_slice", yes(cut));
    Ok(())
}
