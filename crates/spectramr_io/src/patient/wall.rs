//! The wall of the left ventricle between two nested ellipsoids, one region of which has a shape of its
//! own. At the height `z` the radius of the cavity is `(1 - w) ih(z) + w ir(z)` and the section of the
//! wall over the angle alike, `h` the healthy ventricle and `r` the region; `w(angle, z)` is 1 in the
//! region and falls to 0 by a cosine around it.

use super::shape::Con;
use std::f64::consts::PI;

/// Simpson intervals over half the ventricle.
const STEPS: usize = 256;

/// Two ellipsoids: in the plane through the centre the radius of the cavity and the section of the wall
/// over pi, mm and mm^2; the half-lengths of the cavity and of the whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub inner: f64,
    pub section: f64,
    pub half_lengths: [f64; 2],
}

impl Shape {
    /// Radius and section `dz` mm above the centre, 0 beyond the end.
    fn at(&self, dz: f64) -> [f64; 2] {
        let left = self.half_lengths.map(|l| (1.0 - (dz / l).powi(2)).max(0.0));
        let inner = self.inner * left[0].sqrt();
        let outer = (self.inner * self.inner + self.section) * left[1];
        [inner, (outer - inner * inner).max(0.0)]
    }
}

/// A region that goes the share `part` of the way from `rest` to `full` at every height, below 0 the
/// other way.
#[derive(Clone, Copy, Debug)]
pub struct Moving {
    pub rest: Shape,
    pub full: Shape,
    pub part: f64,
    /// Its middle, half-width and border over the angle, rad.
    pub window: [f64; 3],
    /// Its half-height and border along the ventricle, mm.
    pub reach: [f64; 2],
}

impl Moving {
    fn at(&self, dz: f64) -> [f64; 2] {
        let (was, full) = (self.rest.at(dz), self.full.at(dz));
        std::array::from_fn(|i| (was[i] + self.part * (full[i] - was[i])).max(0.0))
    }
}

/// The ventricle at one phase.
#[derive(Clone, Copy, Debug)]
pub struct Ventricle {
    pub healthy: Shape,
    pub region: Option<Moving>,
}

/// 1 up to `flat`, then a cosine to 0 over `taper`.
pub fn window(d: f64, flat: f64, taper: f64) -> f64 {
    match d {
        d if d <= flat => 1.0,
        d if d >= flat + taper => 0.0,
        d => 0.5 * (1.0 + (PI * (d - flat) / taper).cos()),
    }
}

impl Ventricle {
    /// Coefficients of `(1, w, w^2)`, `w` of the angle alone, of the squared radius `dz` mm above the
    /// centre: of the cavity, or with `outer` of everything within the wall.
    fn square(&self, dz: f64, outer: bool) -> [f64; 3] {
        let on = if outer { 1.0 } else { 0.0 };
        let [i0, a0] = self.healthy.at(dz);
        let [mut di, mut da] = [0.0, 0.0];
        if let Some(m) = &self.region {
            let high = window(dz.abs(), m.reach[0], m.reach[1]);
            let [i1, a1] = m.at(dz);
            (di, da) = ((i1 - i0) * high, (a1 - a0) * high);
        }
        [i0 * i0 + on * a0, 2.0 * i0 * di + on * da, di * di]
    }

    /// Radius of the outer surface at the `angle`, rad, `dz` mm above the centre.
    pub fn outer(&self, angle: f64, dz: f64) -> f64 {
        let [q0, q1, q2] = self.square(dz, true);
        let [mid, half, border] = self.angles();
        let off = (angle - mid + PI).rem_euclid(2.0 * PI) - PI;
        let w = window(off.abs(), half, border);
        (q0 + w * (q1 + w * q2)).max(0.0).sqrt()
    }

    fn angles(&self) -> [f64; 3] {
        self.region.map_or([0.0, 0.0, 1.0], |m| m.window)
    }

    /// The cavity, or with `outer` everything within the wall, in the plane `dz` mm above `c`.
    pub fn solid(&self, c: [f64; 3], dz: f64, outer: bool) -> Con {
        let [q0, q1, q2] = self.square(dz, outer);
        Con::Wall {
            c,
            // The squares are those of this plane.
            az: 1e9,
            // A radius of 0 holds no cell, not even one on the axis.
            square: [q0 - 1e-9, q1, q2],
            window: self.angles(),
        }
    }

    /// Area in mm^2 of the plane `dz` mm above the centre.
    pub fn area(&self, dz: f64, outer: bool) -> f64 {
        let [q0, q1, q2] = self.square(dz, outer);
        let [_, half, border] = self.angles();
        // The integrals over the angle of w and of w^2: the taper's means are 1/2 and 3/8.
        let (one, two) = (2.0 * half + border, 2.0 * half + 0.75 * border);
        0.5 * (2.0 * PI * q0 + q1 * one + q2 * two)
    }

    /// Half the length in mm of the cavity or of the whole, that of the region included.
    pub fn end(&self, outer: bool) -> f64 {
        let of = |s: &Shape| s.half_lengths[usize::from(outer)];
        let own = of(&self.healthy);
        self.region.map_or(own, |m| own.max(of(&m.rest)))
    }

    /// Volume in ml.
    pub fn volume(&self, outer: bool) -> f64 {
        let end = self.end(outer);
        let h = end / STEPS as f64;
        let sum: f64 = (0..=STEPS)
            .map(|i| {
                let w = match i {
                    0 | STEPS => 1.0,
                    i => 2.0 + 2.0 * (i % 2) as f64,
                };
                w * self.area(i as f64 * h, outer)
            })
            .sum();
        2.0 * sum * h / 3.0 * 1e-3
    }

    /// Radii in the plane through the centre, in the region's middle or away from it.
    pub fn radii(&self, region: bool) -> [f64; 2] {
        let [inner, section] = match (&self.region, region) {
            (Some(m), true) => m.at(0.0),
            _ => self.healthy.at(0.0),
        };
        [inner, (inner * inner + section).sqrt()]
    }
}
