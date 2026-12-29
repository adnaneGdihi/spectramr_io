//! Diseases of the liver, the gallbladder, the pancreas and the spleen.

use super::liver::PORTA;
use super::pancreas::{self, course};
use super::renal::organs;
use super::tissues::*;
use super::wall::domes;
use super::{P, add, between, grow, note, place, rod};
use crate::core::error::{Error, Result};
use crate::patient::body::*;
use crate::patient::draw::{Rec, floats, put};
use crate::patient::organs::PANCREAS;
use crate::patient::shape::Con;
use crate::patient::tissue::{FAT, FLUID};
use crate::patient::{Ctx, before};

/// The box about a liver in which lesions are looked for.
const LIVER_BOX: (P, P) = ([-50.0, -10.0, 25.0], [100.0, 80.0, 90.0]);

fn no_room(name: &str, radius: f64) -> Error {
    Error::Runtime(format!(
        "patient_twin: no room for a {name} of {radius:.0} mm radius"
    ))
}

/// Several balls anywhere in the liver.
pub fn metastases(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "liver_metastases")?;
    let severity = ctx.severity(0.1, 1.0);
    let count = 3 + (11.0 * severity).round() as usize;
    let mut taken: Vec<(P, f64)> = Vec::new();
    for _ in 0..count {
        let radius = ctx.draws.range(4.0, 7.0 + 13.0 * severity);
        let found = place(
            &mut ctx.draws,
            &o.rest,
            &[LIVER, BLOOD],
            LIVER_BOX,
            (radius, 0.85),
            &taken,
        );
        taken.extend(found.map(|p| (p, radius)));
    }
    if taken.is_empty() {
        return Err(no_room("liver metastasis", 4.0));
    }
    let mut listed = Vec::new();
    for &(p, radius) in &taken {
        let c = o.breath.carry(p, 1.0);
        let ball = solid(c, [radius; 3]);
        mark(ctx.scene, METASTASIS, &[LIVER, BLOOD], vec![ball]);
        listed.push(floats(&[c[0], c[1], c[2], radius]));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "lesions", Rec::I(taken.len() as i64));
    put(ctx.record, "centres_and_radii_mm", Rec::L(listed));
    Ok(())
}

/// One lobulated mass of slow blood anywhere in the liver.
pub fn haemangioma(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "haemangioma")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 5.0 + 23.0 * severity;
    let phase = ctx.draws.range(0.0, std::f64::consts::TAU);
    let found = place(
        &mut ctx.draws,
        &o.rest,
        &[LIVER, BLOOD],
        LIVER_BOX,
        (radius, 0.85),
        &[],
    );
    let p = found.ok_or_else(|| no_room("haemangioma", radius))?;
    let c = o.breath.carry(p, 1.0);
    let mass = Con::Folded {
        c,
        a: [radius; 3],
        depth: 0.16,
        count: 6.0,
        phase,
        sharp: 1.0,
    };
    mark(ctx.scene, HAEMANGIOMA, &[LIVER, BLOOD], vec![mass]);
    note(ctx.record, severity, radius, c);
    Ok(())
}

/// Nodules in a cirrhotic liver.
const NODULES: usize = 130;

/// A scarred liver with nodules inside and on its surface, a small right lobe, a large spleen, and ascites from a
/// severity of 0.4.
pub fn cirrhosis(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "cirrhosis")?;
    let severity = ctx.severity(0.2, 1.0);
    let b = &o.build;
    if severity >= 0.4 {
        let share = (severity - 0.4) / 0.6;
        let [dome, left] = domes(b, &o.breath, 4.0);
        let front = anterior((8.0 + 14.0 * share) * b.size);
        // Around the liver and the spleen, in the gutters beside the colon, and between the loops of bowel.
        for (c, a, from) in [
            ([-84.0, -20.0, 22.0], [80.0, 78.0, 98.0], 0.0),
            ([100.0, -4.0, 28.0], [42.0, 62.0, 76.0], 0.0),
            ([-108.0, -10.0, -78.0], [34.0, 46.0, 84.0], 0.2),
            ([110.0, -10.0, -78.0], [32.0, 46.0, 84.0], 0.2),
            ([0.0, -34.0, -112.0], [112.0, 58.0, 78.0], 0.6),
        ] {
            let c = [c[0] * b.size, c[1] * b.size, c[2]];
            let mut cons = vec![b.cavity(), solid(c, a), front];
            if c[2] > 0.0 {
                cons.push(if c[0] < 0.0 { dome } else { left });
            }
            if share >= from {
                grow(ctx.scene, FLUID, ASCITES, &[FAT], cons);
            }
        }
    }
    mark(ctx.scene, CIRRHOTIC, &[LIVER], vec![]);
    let mut taken: Vec<(P, f64)> = Vec::new();
    for n in 0..NODULES {
        let radius = 4.0 + 9.0 * (1.0 - n as f64 / NODULES as f64) * (0.4 + 0.6 * severity);
        let found = place(
            &mut ctx.draws,
            &o.rest,
            &[LIVER],
            LIVER_BOX,
            (radius, 0.5),
            &taken,
        );
        taken.extend(found.map(|p| (p, radius - 0.8)));
    }
    let [right, left] = domes(b, &o.breath, 3.5);
    for &(p, radius) in &taken {
        let ball = solid(o.breath.carry(p, 1.0), [radius; 3]);
        // A nodule at the surface lifts the capsule, under the diaphragm of its side.
        let dome = if p[0] < 0.0 { right } else { left };
        let cons = vec![b.cavity(), dome, ball];
        grow(ctx.scene, LIVER, REGENERATIVE, &[LIVER, FAT, FLUID], cons);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "nodules", Rec::I(taken.len() as i64));
    put(
        ctx.record,
        "ascites",
        Rec::S(if severity >= 0.4 { "yes" } else { "no" }.into()),
    );
    Ok(())
}

/// Stones that lie at the back of the gallbladder of a patient on the back.
pub fn gallstones(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "gallstones")?;
    let severity = ctx.severity(0.1, 1.0);
    let bag = &o.upper.gallbladder;
    let [ax, ay, az] = o.upper.gallbladder_axes;
    let count = 1 + ctx.draws.below(1 + (6.0 * severity) as usize);
    let largest = 4.4 + 3.4 * severity;
    let mut sizes = Vec::new();
    // The lowest end is the one at the back; the stones lie one after the other from there to the front.
    let mut along = 0.55 * az;
    for n in 0..count {
        let r = if n == 0 {
            largest
        } else {
            largest * ctx.draws.range(0.5, 0.9)
        };
        let wide = (1.0 - (along / az).powi(2)).max(0.0).sqrt();
        let c = bag.at([0.2 * ax * wide, (ay * wide - r).max(0.0), along]);
        let stone = Con::Folded {
            c,
            a: [r; 3],
            depth: 0.12,
            count: 5.0,
            phase: n as f64,
            sharp: 1.0,
        };
        mark(ctx.scene, GALLSTONE, &[BILE], vec![stone]);
        sizes.push(2.0 * r);
        along -= 2.1 * r;
        if along < -0.8 * az {
            break;
        }
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "stones", Rec::I(sizes.len() as i64));
    put(ctx.record, "diameters_mm", floats(&sizes));
    put(ctx.record, "centre_mm", floats(&bag.c));
    Ok(())
}

/// A mass in the head or the body of the pancreas with a wide duct behind it; one in the head closes the bile duct
/// too.
pub fn pancreatic_cancer(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "pancreatic_cancer")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 6.0 + 14.0 * severity;
    let run = course(o.build.size, &o.breath);
    let head = ctx.draws.unit() < 0.7;
    let share = ctx.draws.range(0.1, 0.6);
    let (c, rest) = match head {
        true => (add(run[0], [2.0, 0.0, -6.0 + 12.0 * share]), &run[1..]),
        false => (between(run[1], run[2], 0.5 * share), &run[2..]),
    };
    let wide = 1.5 + 2.5 * severity;
    let duct = [PANCREAS, FLUID];
    let mut from = c;
    for &to in rest {
        grow(
            ctx.scene,
            BILE,
            DILATED_DUCT,
            &duct,
            vec![rod(from, to, [wide, 0.8 * wide])],
        );
        from = to;
    }
    if head {
        let s = o.build.size;
        let porta = o.breath.carry([PORTA[0] * s, PORTA[1] * s, PORTA[2]], 1.0);
        let over = [BILE, LIVER, BLOOD, FAT, PANCREAS, FLUID];
        let bile = 3.5 + 3.5 * severity;
        grow(
            ctx.scene,
            BILE,
            DILATED_DUCT,
            &over,
            vec![rod(porta, c, [bile, bile])],
        );
        for to in [[-78.0, -4.0, 40.0], [-20.0, -40.0, 50.0]] {
            let to = o.breath.carry([to[0] * s, to[1] * s, to[2]], 1.0);
            let branch = rod(porta, to, [0.7 * bile, 1.5]);
            grow(
                ctx.scene,
                BILE,
                DILATED_DUCT,
                &[LIVER, FAT, BILE],
                vec![branch],
            );
        }
    }
    let ball = solid(c, [radius, 0.9 * radius, radius]);
    let near = [PANCREAS, FLUID, FAT, BILE];
    grow(ctx.scene, PANCREAS, PANCREATIC_CANCER, &near, vec![ball]);
    note(ctx.record, severity, radius, c);
    put(
        ctx.record,
        "part",
        Rec::S(if head { "head" } else { "body" }.into()),
    );
    put(ctx.record, "duct_mm", Rec::F(2.0 * wide));
    put(ctx.record, "follows_liver", Rec::F(pancreas::FOLLOWS));
    Ok(())
}

/// The spleen is larger already: it marks no cells.
pub fn splenomegaly(ctx: &mut Ctx) -> Result<()> {
    before::apply(ctx)
}
