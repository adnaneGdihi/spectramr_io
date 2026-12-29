//! How much a womb holds from week 24 to 36, and the shapes that hold it: the fetus, its placenta and the fluid round
//! them fill the womb between them. The volumes are published; shapes and proportions are assumptions fitted to them.

use super::body::solid;
use super::shape::Con;
use std::f64::consts::PI;

/// Amniotic fluid, ml: the mean from week 22 to 39 of 705 pregnancies (Brace and Wolf 1989, as given in
/// 10.7863/jum.2011.30.11.1573; the means of the weeks lie between 630 and 817).
const FLUID_ML: f64 = 777.0;

/// Volume of the fetus, ml: its median weight (Hadlock 1991, Radiology 181:129) through the relation of weight and volume in MRI
/// that 10.64898/2026.01.16.26344259 quotes.
pub(super) fn fetus_ml(weeks: f64) -> f64 {
    let grams = (0.578 + 0.332 * weeks - 0.00354 * weeks * weeks).exp();
    (grams - 120.0) / 1.031
}

/// Volume of the placenta in MRI, ml (Leon 2018, 10.1007/s00247-018-4213-x).
pub(super) fn placenta_ml(weeks: f64) -> f64 {
    8.3 + weeks * (-13.3 + weeks * (1.6 - 0.02 * weeks))
}

fn ball(a: [f64; 3]) -> f64 {
    4.0 / 3.0 * PI * a[0] * a[1] * a[2] * 1e-3
}

/// The semi-axes of the inside of the womb, mm; it grows a little slimmer with `grown`, 0 at week 24 and 1 at 36.
pub(super) fn womb(weeks: f64, grown: f64) -> [f64; 3] {
    let shape = [0.62 - 0.08 * grown, 0.58 - 0.035 * grown, 1.0];
    let ml = fetus_ml(weeks) + placenta_ml(weeks) + FLUID_ML;
    shape.map(|v| v * (ml / ball(shape)).cbrt())
}

/// The volumes that are drawn for, ml, under the names of the record.
pub(super) fn volumes(weeks: f64) -> [(&'static str, f64); 3] {
    [
        ("fetus", fetus_ml(weeks)),
        ("placenta", placenta_ml(weeks)),
        ("amniotic_fluid", FLUID_ML),
    ]
}

/// How much flatter the free side of the placenta is than the wall, and the ellipsoid round the pole of the wall that thins its
/// rim: its width over that of the womb and its depth over the depth of the womb.
const FLAT: f64 = 1.06;
const RIM: (f64, f64) = (0.8255, 1.35);

/// The placenta on the wall of the womb `(c, a)` that lies towards `-away` along y, between the wall and a flatter
/// ellipsoid moved `thick` mm inwards, with a rim that thins out. Returns its constraints and `thick`.
pub(super) fn placenta(c: [f64; 3], a: [f64; 3], away: f64, weeks: f64) -> (Vec<Con>, f64) {
    const RINGS: usize = 200;
    let share = placenta_ml(weeks) / (PI * a[0] * a[1] * a[2] * 1e-3);
    let dome = |r: f64| (1.0 - r * r).max(0.0).sqrt();
    // The volume of a thickness, both as shares of the womb: rings of the height between the surfaces.
    let volume = |thick: f64| -> f64 {
        let ring = |i: usize| {
            let r = RIM.0 * (i as f64 + 0.5) / RINGS as f64;
            let free = thick + 1.0 - dome(r / FLAT);
            let height = free.min(RIM.1 * dome(r / RIM.0)) - (1.0 - dome(r));
            2.0 * r * height.max(0.0) * RIM.0 / RINGS as f64
        };
        (0..RINGS).map(ring).sum()
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..30 {
        let middle = 0.5 * (low + high);
        if volume(middle) < share {
            low = middle;
        } else {
            high = middle;
        }
    }
    let thick = high * a[1];
    let free = Con::Out {
        c: [c[0], c[1] + away * thick, c[2]],
        a: [a[0] * FLAT, a[1], a[2] * FLAT],
        rot: 0.0,
    };
    let pole = [c[0], c[1] - away * a[1], c[2]];
    let rim = solid(pole, [RIM.0 * a[0], RIM.1 * a[1], RIM.0 * a[2]]);
    (vec![solid(c, a), free, rim], thick)
}

/// Centre and semi-axes of a part of a curled-up fetus, mm, of a size at which all of them hold `PARTS_ML`: to the front, to the
/// side and away from the head, from the neck on. One of a pair is mirrored.
struct Part {
    at: [f64; 3],
    axes: [f64; 3],
    pair: bool,
    /// Half the length of the bone in it as a share of the part's own, along the axis of that number.
    bone: Option<usize>,
}

const fn part(at: [f64; 3], axes: [f64; 3], pair: bool, bone: Option<usize>) -> Part {
    Part {
        at,
        axes,
        pair,
        bone,
    }
}

/// Trunk, shoulders, hips, upper arms, forearms, thighs and lower legs.
const PARTS: [Part; 7] = [
    part([-9.0, 0.0, 77.0], [53.0, 48.0, 83.0], false, None),
    part([-12.0, 0.0, 32.0], [47.0, 51.0, 36.0], false, None),
    part([6.0, 0.0, 134.0], [52.0, 41.0, 46.0], false, None),
    part([22.0, 38.0, 50.0], [21.0, 15.0, 47.0], true, Some(2)),
    part([47.0, 21.0, 43.0], [22.0, 17.0, 24.0], true, None),
    part([22.0, 23.0, 110.0], [40.0, 24.0, 26.0], true, Some(0)),
    part([52.0, 15.0, 81.0], [18.0, 20.0, 45.0], true, Some(2)),
];
/// The volume of their union, and the share of the head that no part shares with it.
const PARTS_ML: f64 = 1413.0;
const FREE: f64 = 0.91;

/// The body of a fetus: its trunk `(centre, semi-axes)`, all parts and the bones in them.
pub(super) struct Body {
    pub trunk: ([f64; 3], [f64; 3]),
    pub parts: Vec<Con>,
    pub bones: Vec<Con>,
}

/// The body below the head `(centre, semi-axes)`, that looks along `face` x.
pub(super) fn body(head: [f64; 3], skull: [f64; 3], face: f64, weeks: f64) -> Body {
    let size = ((fetus_ml(weeks) - FREE * ball(skull)) / PARTS_ML).cbrt();
    let neck = [
        head[0] - 6.0 * face * size,
        head[1],
        head[2] + 0.47 * skull[2],
    ];
    let place = |p: &Part, side: f64| {
        [
            neck[0] + face * size * p.at[0],
            neck[1] + side * size * p.at[1],
            neck[2] + size * p.at[2],
        ]
    };
    let scaled = |p: &Part| p.axes.map(|v| v * size);
    let (mut parts, mut bones) = (Vec::new(), Vec::new());
    for p in &PARTS {
        for side in [1.0, -1.0].into_iter().take(1 + usize::from(p.pair)) {
            let (at, axes) = (place(p, side), scaled(p));
            parts.push(solid(at, axes));
            if let Some(along) = p.bone {
                let mut inner = [3.0 * size; 3];
                inner[along] = 0.75 * axes[along];
                bones.push(solid(at, inner));
            }
        }
    }
    Body {
        trunk: (place(&PARTS[0], 1.0), scaled(&PARTS[0])),
        parts,
        bones,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_volumes_are_those_of_their_sources() {
        // The table of Hadlock 1991 holds 670, 1559 and 2813 g.
        for (weeks, grams) in [(24.0, 670.0), (30.0, 1559.0), (36.0, 2813.0)] {
            assert!((fetus_ml(weeks) * 1.031 + 120.0 - grams).abs() < 2.0);
        }
        assert!((placenta_ml(30.0) - 509.3).abs() < 0.1);
        let a = womb(30.0, 0.5);
        let ml = fetus_ml(30.0) + placenta_ml(30.0) + FLUID_ML;
        assert!((ball(a) - ml).abs() < 1e-6 * ml);
    }

    #[test]
    fn the_placenta_thickens_with_its_volume() {
        // In the womb a placenta is 2 to 5 cm thick.
        for (weeks, grown) in [(24.0, 0.0), (30.0, 0.5), (36.0, 1.0)] {
            let (cons, thick) = placenta([0.0; 3], womb(weeks, grown), 1.0, weeks);
            assert_eq!(cons.len(), 3);
            assert!((25.0..45.0).contains(&thick), "{weeks}: {thick}");
        }
    }
}
