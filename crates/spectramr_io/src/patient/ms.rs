//! Multiple sclerosis: 3 to 20 ovoid white-matter lesions in periventricular (touching a
//! ventricle, long axis perpendicular to it), juxtacortical (touching the cortex) and
//! infratentorial sites (Filippi 2019). Lesion centres lie on slice planes; the first lesion is
//! periventricular on slice 0, so the reference slice always cuts one.

use super::brain::Brain;
use super::draw::{Draws, Rec, floats, put};
use super::shape::{Con, Prim, Scene, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

#[derive(Clone, Copy, PartialEq)]
enum Site {
    Periventricular,
    Juxtacortical,
    Infratentorial,
}

struct Lesion {
    site: Site,
    centre: [f64; 3],
    long: f64,
    short: f64,
    angle: f64,
}

const WHITE_TISSUE: [u8; 2] = [WHITE, CB_WHITE];

/// A candidate centre and long-axis angle at `site`, or `None` when this draw does not satisfy it.
fn place(
    d: &mut Draws,
    scene: &Scene,
    b: &Brain,
    site: Site,
    long: f64,
    short: f64,
    z: f64,
) -> Option<([f64; 2], f64)> {
    let at = |p: [f64; 2]| scene.eval([p[0], p[1], z]).0;
    match site {
        Site::Periventricular => {
            // The last ventricle is the third: its walls are deep grey.
            let v = &b.ventricles[d.below(b.ventricles.len() - 1)];
            let (p, n) = v.boundary(d.range(0.0, TAU), z)?;
            let step = |s: f64| [p[0] + s * n[0], p[1] + s * n[1]];
            if at(step(-1.0)) != VENTRICLE || at(step(1.0)) != WHITE {
                return None;
            }
            let c = step(long / 2.0 - 0.5);
            (at(c) == WHITE).then(|| (c, n[1].atan2(n[0])))
        }
        Site::Juxtacortical => {
            let th = d.range(0.0, TAU);
            let dir = [th.cos(), th.sin()];
            let on = |r: f64| [r * b.pial[0] * dir[0], r * b.pial[1] * dir[1]];
            let r = (0..120)
                .map(|i| 1.0 - 0.005 * f64::from(i))
                .find(|&r| at(on(r)) == WHITE)?;
            let out = on(r);
            let len = out[0].hypot(out[1]);
            let u = [out[0] / len, out[1] / len];
            let step = |s: f64| [out[0] + s * u[0], out[1] + s * u[1]];
            let c = step(0.5 - short / 2.0);
            // Cortex just beyond the lesion's outer side: it touches it.
            (at(c) == WHITE && at(step(1.0)) == CORTEX).then_some((c, th + TAU / 4.0))
        }
        Site::Infratentorial => {
            let e = &b.cerebellum;
            let c = [
                e.c[0] + d.range(-0.8, 0.8) * e.a[0],
                e.c[1] + d.range(-0.8, 0.8) * e.a[1],
            ];
            let c = if d.unit() < 0.25 {
                [d.range(-9.0, 9.0), d.range(18.0, 33.0)]
            } else {
                c
            };
            (at(c) == CB_WHITE || at(c) == CB_GREY).then(|| (c, d.range(0.0, TAU)))
        }
    }
}

fn lesion(
    d: &mut Draws,
    scene: &Scene,
    b: &Brain,
    k: usize,
    severity: f64,
    done: &[Lesion],
) -> Result<Lesion> {
    let site = match k {
        0 => Site::Periventricular,
        1 => Site::Juxtacortical,
        2 => Site::Infratentorial,
        _ => match d.unit() {
            u if u < 0.5 => Site::Periventricular,
            u if u < 0.85 => Site::Juxtacortical,
            _ => Site::Infratentorial,
        },
    };
    for _ in 0..2000 {
        let long = d.range(3.0, 3.0 + 12.0 * severity);
        let short = (long * d.range(0.45, 0.7)).max(2.0);
        let z = match (k, site) {
            (0, _) => 0.0,
            (_, Site::Infratentorial) => b.fossa() - 5.0 * d.below(3) as f64,
            _ => 5.0 * d.below(5) as f64 - 10.0,
        };
        let Some((c, angle)) = place(d, scene, b, site, long, short, z) else {
            continue;
        };
        // Both quarter points of the long axis must be paintable, so most of the lesion shows.
        let paintable = [-long / 4.0, long / 4.0].iter().all(|r| {
            let t = scene
                .eval([c[0] + r * angle.cos(), c[1] + r * angle.sin(), z])
                .0;
            match site {
                Site::Infratentorial => t == CB_WHITE || t == CB_GREY,
                _ => WHITE_TISSUE.contains(&t),
            }
        });
        if !paintable {
            continue;
        }
        let centre = [c[0], c[1], z];
        let clear = done.iter().all(|o| {
            let gap: f64 = (0..3).map(|i| (o.centre[i] - centre[i]).powi(2)).sum();
            gap.sqrt() > (o.long + long) / 2.0 + 2.0
        });
        if clear {
            return Ok(Lesion {
                site,
                centre,
                long,
                short,
                angle,
            });
        }
    }
    Err(Error::Runtime(format!(
        "patient_twin: no room for lesion {k} of this seed"
    )))
}

pub fn apply(ctx: &mut Ctx) -> Result<()> {
    let Anat::Brain(brain) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: multiple_sclerosis needs a brain".into(),
        ));
    };
    let severity = ctx
        .spec
        .severity
        .unwrap_or_else(|| ctx.draws.range(0.1, 1.0));
    let count = (3.0 + 17.0 * severity).round().min(20.0) as usize;
    let mut lesions = Vec::new();
    for k in 0..count {
        lesions.push(lesion(
            &mut ctx.draws,
            ctx.scene,
            brain,
            k,
            severity,
            &lesions,
        )?);
    }
    let mut listed = Vec::new();
    let mut volume = 0.0;
    for l in &lesions {
        let over = match l.site {
            Site::Infratentorial => mask(&[CB_WHITE, CB_GREY]),
            _ => mask(&WHITE_TISSUE),
        };
        let axes = [l.long / 2.0, l.short / 2.0, l.short / 2.0];
        let cons = vec![Con::In {
            c: l.centre,
            a: axes,
            rot: l.angle,
        }];
        ctx.scene.push(Prim {
            tissue: None,
            state: Some(MS),
            over,
            cons,
        });
        volume += 4.0 / 3.0 * std::f64::consts::PI * axes.iter().product::<f64>();
        let mut row = Vec::new();
        let site = match l.site {
            Site::Periventricular => "periventricular",
            Site::Juxtacortical => "juxtacortical",
            Site::Infratentorial => "infratentorial",
        };
        put(&mut row, "site", Rec::S(site.into()));
        put(&mut row, "centre_mm", floats(&l.centre));
        put(&mut row, "long_axis_mm", Rec::F(l.long));
        put(&mut row, "short_axis_mm", Rec::F(l.short));
        put(&mut row, "angle_rad", Rec::F(l.angle));
        listed.push(Rec::M(row));
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "lesion_count", Rec::I(count as i64));
    put(ctx.record, "lesion_volume_mm3", Rec::F(volume));
    put(ctx.record, "lesions", Rec::L(listed));
    put(
        ctx.record,
        "slice_rule",
        Rec::S("lesion 0 is centred on slice 0".into()),
    );
    Ok(())
}
