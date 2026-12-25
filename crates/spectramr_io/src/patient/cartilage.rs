//! Focal cartilage damage: one to three defects on the femoral or tibial cartilage. Depth (a
//! fraction of the local thickness, 0.25 to 1) is taken from the articular surface and filled with
//! fluid; the cartilage around and below it is degenerated (raised T1 and T2).

use super::draw::{Rec, put};
use super::knee::{Knee, disc, hole};
use super::shape::{Con, Prim, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

/// Width of degenerated cartilage beyond each edge of a defect, mm.
const MARGIN: f64 = 3.0;
/// (surface is femur, direction of the defect in degrees) of the first, second and third defect.
const SITES: [(bool, f64); 3] = [(true, 90.0), (false, 90.0), (true, 145.0)];

/// The two half-planes of the sector `mid +- half` rad seen from `c`.
fn sector(c: [f64; 2], mid: f64, half: f64) -> [Con; 2] {
    let (s0, c0) = (mid - half).sin_cos();
    let (s1, c1) = (mid + half).sin_cos();
    [
        Con::Half {
            nx: s0,
            ny: -c0,
            d: s0 * c[0] - c0 * c[1],
        },
        Con::Half {
            nx: -s1,
            ny: c1,
            d: -s1 * c[0] + c1 * c[1],
        },
    ]
}

/// The cartilage between radii `inner` and `outer` of one surface, within an arc of `arc` mm.
fn band(c: [f64; 2], inner: f64, outer: f64, mid: f64, arc: f64) -> Vec<Con> {
    let [a, b] = sector(c, mid, arc / (2.0 * outer));
    vec![disc(c, outer), hole(c, inner), a, b]
}

pub fn apply(ctx: &mut Ctx) -> Result<()> {
    let Anat::Knee(k) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: cartilage_damage needs a knee".into(),
        ));
    };
    let Knee {
        femur,
        femur_radius: rf,
        femur_cartilage: tf,
        tibia,
        tibia_radius: rt,
        tibia_cartilage: tt,
    } = *k;
    let severity = ctx
        .spec
        .severity
        .unwrap_or_else(|| ctx.draws.range(0.1, 1.0));
    let count = 1 + ctx.draws.below(3);
    let mut listed = Vec::new();
    for (i, &(on_femur, deg)) in SITES.iter().enumerate().take(count) {
        let shrink = if i == 0 {
            1.0
        } else {
            ctx.draws.range(0.7, 1.0)
        };
        let width = 4.0 + 16.0 * severity * shrink;
        let depth = 0.25 + 0.75 * severity * shrink;
        let mid = (deg + ctx.draws.range(-8.0, 8.0)).to_radians();
        // Across the slice the defect is as wide as it is long; slice 0 cuts its middle.
        let cut = ctx.z.abs() <= width / 2.0;
        // In a volume the defect is round: its arc shrinks away from the middle.
        let chord = match ctx.volume {
            true => width * (1.0 - (2.0 * ctx.z / width).powi(2)).max(0.0).sqrt(),
            false => width,
        };
        let (c, t, inner, outer, lost) = if on_femur {
            (femur, tf, rf, rf + tf, (rf + tf * (1.0 - depth), rf + tf))
        } else {
            (tibia, tt, rt - tt, rt, (rt - tt, rt - tt + tt * depth))
        };
        if cut {
            for (state, tissue, (a, b), arc) in [
                (DEGENERATE, None, (inner, outer), chord + 2.0 * MARGIN),
                (LOST, Some(FLUID), lost, chord),
            ] {
                let cons = band(c, a, b, mid, arc);
                ctx.scene.push(Prim {
                    tissue,
                    state: Some(state),
                    over: mask(&[CARTILAGE]),
                    cons,
                });
            }
        }
        let mut row = Vec::new();
        put(
            &mut row,
            "surface",
            Rec::S(if on_femur { "femur" } else { "tibia" }.into()),
        );
        put(&mut row, "width_mm", Rec::F(width));
        put(&mut row, "depth_fraction", Rec::F(depth));
        put(&mut row, "depth_mm", Rec::F(depth * t));
        put(&mut row, "direction_rad", Rec::F(mid));
        put(
            &mut row,
            "in_slice",
            Rec::S(if cut { "yes" } else { "no" }.into()),
        );
        listed.push(Rec::M(row));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "defect_count", Rec::I(count as i64));
    put(ctx.record, "defects", Rec::L(listed));
    Ok(())
}
