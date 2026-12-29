//! Diseases of the uterus and the ovaries.

use super::female::Female;
use super::tissues::*;
use super::{add, grow};
use crate::core::error::{Error, Result};
use crate::patient::body::*;
use crate::patient::draw::{Rec, floats, put};
use crate::patient::organs::MYOMETRIUM;
use crate::patient::shape::{Con, mask};
use crate::patient::tissue::{FAT, FLUID, MUSCLE};
use crate::patient::{Anat, Ctx};
use std::f64::consts::TAU;

/// The soft tissue that gives way to a mass.
const AROUND: [u8; 12] = [
    FAT, MUSCLE, URINE, BOWEL, GAS, FLUID, BLOOD, MYOMETRIUM, JUNCTIONAL, ENDOMETRIUM, CERVIX, OVARY,
];

fn organs<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Female> {
    match ctx.anat {
        Anat::Female(f) => Ok(f),
        _ => Err(Error::Runtime(format!(
            "patient_twin: {name} needs a female pelvis"
        ))),
    }
}

/// Where in the wall a fibroid sits: its name, how far out its centre lies as a share of the wall, the share of its
/// radius by which that moves out, and how much muscle stays around it, mm. Half of them sit within the wall.
const SEATS: [(&str, f64, f64, f64); 4] = [
    ("submucosal", 0.2, 0.45, 5.0),
    ("intramural", 0.5, 0.6, 4.0),
    ("intramural", 0.5, 0.6, 4.0),
    ("subserosal", 1.0, 0.7, 0.0),
];

/// One round mass in the wall of the uterus.
pub fn fibroid(ctx: &mut Ctx) -> Result<()> {
    let f = organs(ctx, "fibroid")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 6.0 + 29.0 * severity;
    let (seat, share, out, muscle) = SEATS[ctx.draws.below(SEATS.len())];
    // From the front over the fundus to the back: away from the cervix.
    let up = ctx.draws.range(0.0, 0.85);
    let turn = ctx.draws.range(0.0, TAU);
    let phase = ctx.draws.range(0.0, TAU);
    let flat = (1.0f64 - up * up).sqrt();
    let to = [flat * turn.cos(), flat * turn.sin(), up];
    let p = std::array::from_fn(|i| {
        let wall = f.lining[i] + share * (f.axes[i] - f.lining[i]);
        to[i] * (wall + out * radius)
    });
    let c = f.uterus.at(p);
    let mass = Con::Folded {
        c,
        a: [radius; 3],
        depth: 0.06,
        count: 4.0,
        phase,
        sharp: 1.0,
    };
    // The wall stretches over the mass; only a submucosal one takes the place of the lining.
    let around = mask(&AROUND) & !mask(&[ENDOMETRIUM, JUNCTIONAL, CERVIX, OVARY]);
    if muscle > 0.0 {
        let stretched = solid(c, [radius + muscle; 3]);
        ctx.scene.paint(MYOMETRIUM, around, vec![stretched]);
    }
    let kept = |t: &u8| seat == "submucosal" || *t != ENDOMETRIUM;
    let over: Vec<u8> = AROUND.into_iter().filter(kept).collect();
    grow(ctx.scene, MYOMETRIUM, FIBROID, &over, vec![mass]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "seat", Rec::S(seat.into()));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    Ok(())
}

/// One simple cyst that has grown out of an ovary, in a wall of its tissue.
pub fn ovarian_cyst(ctx: &mut Ctx) -> Result<()> {
    let f = organs(ctx, "ovarian_cyst")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 13.0 + 27.0 * severity;
    let i = ctx.draws.below(2);
    let side = [-1.0, 1.0][i];
    let ovary = &f.ovaries[i];
    // It grows up and forward, where there is room.
    let lean = ctx.draws.range(-0.3, 0.3);
    let out = radius - 0.4 * f.ovary_axes[0];
    let c = add(ovary.c, [0.15 * side * out, (lean - 0.55) * out, 0.8 * out]);
    ctx.scene.paint(OVARY, mask(&AROUND), vec![solid(c, [radius; 3])]);
    let inner = solid(c, [radius - 1.5; 3]);
    grow(ctx.scene, FLUID, OVARIAN_CYST, &[OVARY], vec![inner]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(["right", "left"][i].into()));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    Ok(())
}

/// A mass that fills the cavity of the uterus and grows into its wall.
pub fn endometrial_cancer(ctx: &mut Ctx) -> Result<()> {
    let f = organs(ctx, "endometrial_cancer")?;
    let severity = ctx.severity(0.1, 1.0);
    let wall = f.axes[1] - f.lining[1];
    // Its centre lies in the lining; the depth is the share of the wall it reaches through.
    let depth = 0.85 * severity;
    let front = ctx.draws.side();
    let high = ctx.draws.range(0.0, 0.5) * f.lining[2];
    let reach = f.lining[1] + depth * wall;
    let a = [
        (0.4 + 0.6 * severity) * f.lining[0],
        0.7 * reach,
        (0.35 + 0.35 * severity) * f.lining[2],
    ];
    let at = [0.0, front * 0.3 * reach, high];
    let over = [ENDOMETRIUM, JUNCTIONAL, MYOMETRIUM, FLUID];
    let mass = f.uterus.solid(at, a);
    grow(ctx.scene, ENDOMETRIUM, ENDOMETRIAL_CANCER, &over, vec![mass]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "wall_share", Rec::F(depth));
    put(ctx.record, "centre_mm", floats(&f.uterus.at(at)));
    Ok(())
}
