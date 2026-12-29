//! Diseases of the neck: nodules of the thyroid, large lymph nodes beside the vessels and a lesion of the cord. Sizes
//! and places are assumptions.

use super::body::{mark, solid};
use super::draw::{Rec, Record, floats, put};
use super::late::{CORD_LESION, NODE, NODULE, NODULE_CYST};
use super::neck::Neck;
use super::organs::{CORD_GREY, CORD_WHITE, THYROID};
use super::shape::Con;
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::PI;

fn neck<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Neck> {
    match ctx.anat {
        Anat::Neck(n) => Ok(n),
        _ => Err(Error::Runtime(format!("patient_twin: {name} needs a neck"))),
    }
}

/// One to three nodules in the lobes; the first lies on the reference slice and may hold fluid.
pub(super) fn nodule(ctx: &mut Ctx) -> Result<()> {
    let n = neck(ctx, "thyroid_nodule")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let count = 1 + ctx.draws.below(1 + (2.0 * severity).round() as usize);
    let wet = ctx.draws.unit();
    let mut rows = Vec::new();
    for i in 0..count {
        let s = if i % 2 == 0 { side } else { -side };
        let r = (2.5 + 8.5 * severity)
            * if i == 0 {
                1.0
            } else {
                ctx.draws.range(0.4, 0.7)
            };
        let [x, y, z] = n.lobe;
        let up = if i == 0 {
            0.0
        } else {
            ctx.draws.range(-0.5, 0.5) * n.semi[2]
        };
        let c = [s * x, y, z + up];
        // A large nodule widens its lobe, up to the vessels and the windpipe.
        let over = [THYROID, FAT, MUSCLE];
        mark(
            ctx.scene,
            NODULE,
            &over,
            vec![solid(c, [r.min(n.semi[0] + 3.0), r, 1.2 * r])],
        );
        let fluid = if i == 0 && wet > 0.4 {
            0.7 * wet * r
        } else {
            0.0
        };
        if fluid > 1.0 {
            mark(
                ctx.scene,
                NODULE_CYST,
                &over,
                vec![solid(c, [fluid.min(n.semi[0]), fluid, 1.2 * fluid])],
            );
        }
        let mut row = Record::new();
        put(&mut row, "centre_mm", floats(&c));
        put(&mut row, "diameter_mm", Rec::F(2.0 * r));
        put(&mut row, "cyst_diameter_mm", Rec::F(2.0 * fluid));
        rows.push(Rec::M(row));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "nodules", Rec::L(rows));
    Ok(())
}

/// Two to six large nodes in the fat under the sternomastoid and beside the vessels, most of them on one side.
pub(super) fn nodes(ctx: &mut Ctx) -> Result<()> {
    let n = neck(ctx, "lymph_node")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let count = 2 + (4.0 * severity).round() as usize;
    let mut rows = Vec::new();
    for i in 0..count {
        let s = if i % 3 == 2 { -side } else { side };
        // The short axis is more than the 10 mm of a node of normal size.
        let short = (5.2 + 4.5 * severity)
            * if i == 0 {
                1.0
            } else {
                ctx.draws.range(0.85, 1.0)
            };
        let [x, y] = n.beside;
        let place = [0.0, 24.0, -10.0, -26.0, 36.0, -38.0][i];
        let c = [
            s * (x + ctx.draws.range(-2.0, 3.0)),
            y + ctx.draws.range(0.0, 6.0),
            place,
        ];
        let node = Con::In {
            c,
            a: [short, 1.25 * short, 1.6 * short],
            rot: s * -0.4,
        };
        mark(ctx.scene, NODE, &[FAT, MUSCLE], vec![node]);
        let mut row = Record::new();
        put(&mut row, "centre_mm", floats(&c));
        put(&mut row, "short_axis_mm", Rec::F(2.0 * short));
        rows.push(Rec::M(row));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "nodes", Rec::L(rows));
    Ok(())
}

/// A long lesion on one side of the back of the cord, as multiple sclerosis makes them.
pub(super) fn cord(ctx: &mut Ctx) -> Result<()> {
    let n = neck(ctx, "cord_lesion")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let across = 1.6 + 1.8 * severity;
    let long = 5.0 + 15.0 * severity;
    let c = [
        n.cord[0] + side * ctx.draws.range(1.0, 2.6),
        n.cord[1] + ctx.draws.range(0.0, 1.5),
        0.0,
    ];
    let a = [across, 0.8 * across, long];
    mark(
        ctx.scene,
        CORD_LESION,
        &[CORD_WHITE, CORD_GREY],
        vec![solid(c, a)],
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "length_mm", Rec::F(2.0 * long));
    put(
        ctx.record,
        "volume_mm3",
        Rec::F(4.0 / 3.0 * PI * a[0] * a[1] * a[2]),
    );
    Ok(())
}
