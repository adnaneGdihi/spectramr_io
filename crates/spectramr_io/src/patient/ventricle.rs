//! The left ventricle as two nested ellipsoids whose wall may move differently in one region: how far
//! it contracts for an ejection fraction, the territory of an infarct that moves less, and the volumes
//! that follow. Without a [`Function`] the heart is that of `super::heart` alone.
//!
//! In a plane at height `z` the cavity is `r^2 <= (e0 + e1 w)^2 (1 - z^2/li^2)` and the wall reaches
//! `r^2 <= ((e0 + e1 w)^2 + a0 + a1 w) (1 - z^2/lo^2)`; `w(angle, z)` is 1 in the region and falls to 0
//! by a cosine around it. So the section of the wall over any angle is that of its two materials.

use super::draw::{Rec, Record, floats, put};
use super::heart::{EJECTION, LENGTH, SHORTENING};
use super::shape::Con;
use super::{Spec, refuse};
use crate::core::error::Result;
use std::f64::consts::PI;

/// Height over which a region still moves as its centre, and the taper after it, mm.
const REACH: [f64; 2] = [30.0, 15.0];
/// The strongest contraction, over that of the healthy ventricle: the cavity radius falls to 0.46.
const MOST: f64 = 1.5;
/// Thickness of a chronic scar over that of the wall, unless given (an assumption).
const SCAR: f64 = 0.6;
/// Simpson intervals over half the ventricle.
const STEPS: usize = 256;

/// Contraction of an infarcted wall over that of the rest: 1 moves normally, 0 rests, below 0 bulges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    /// Follows the depth of the infarct, which its severity sets.
    Graded,
    Share(f64),
}

/// How the ventricle works; what is `None` is that of the healthy heart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Function {
    /// Lowest and highest ejection fraction, one value drawn between them.
    pub ejection: Option<(f64, f64)>,
    /// Size of the cavity and thickness of the wall over the healthy ones.
    pub cavity: f64,
    pub wall: f64,
    pub region: Motion,
    /// Thickness of a chronic scar over that of the wall.
    pub scar: f64,
    /// Width over which the motion returns to normal beside the region, degrees.
    pub border_deg: f64,
}

/// The angle and its half-width, rad, that an infarct holds at rest.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub mid: f64,
    pub half: f64,
    /// Share of the wall that is dead, from the cavity outwards.
    pub depth: f64,
    pub chronic: bool,
}

impl Region {
    fn part(&self, f: &Function) -> f64 {
        match f.region {
            Motion::Share(part) => part,
            // The wall thickens by 1.0 mm where the scar takes half or more of it and by 4.3 mm in
            // normal muscle (Muehling 2007); a depth is 0.5 to 1.
            Motion::Graded => 1.0 - self.depth,
        }
    }
}

/// The ventricle at one phase, mm.
#[derive(Clone, Copy, Debug)]
pub struct Ventricle {
    pub inner: [f64; 2],
    pub section: [f64; 2],
    pub half_lengths: [f64; 2],
    window: [f64; 3],
}

/// 1 up to `flat`, then a cosine to 0 over `taper`.
fn window(d: f64, flat: f64, taper: f64) -> f64 {
    match d {
        d if d <= flat => 1.0,
        d if d >= flat + taper => 0.0,
        d => 0.5 * (1.0 + (PI * (d - flat) / taper).cos()),
    }
}

impl Ventricle {
    /// Coefficients of `(1, w, w^2)` of the squared radius in the plane through the centre.
    fn square(&self, outer: bool) -> [f64; 3] {
        let ([e0, e1], [a0, a1]) = (self.inner, self.section);
        let on = if outer { 1.0 } else { 0.0 };
        [e0 * e0 + on * a0, 2.0 * e0 * e1 + on * a1, e1 * e1]
    }

    /// The cavity, or with `outer` everything within the wall, in the plane `dz` mm above `c`.
    pub fn solid(&self, c: [f64; 3], dz: f64, outer: bool) -> Con {
        let [q0, q1, q2] = self.square(outer);
        let high = window(dz.abs(), REACH[0], REACH[1]);
        Con::Wall {
            c,
            az: self.half_lengths[usize::from(outer)],
            square: [q0, q1 * high, q2 * high * high],
            window: self.window,
        }
    }

    /// Area in mm^2 of the plane `dz` mm above the centre.
    pub fn area(&self, dz: f64, outer: bool) -> f64 {
        let left = 1.0 - (dz / self.half_lengths[usize::from(outer)]).powi(2);
        if left <= 0.0 {
            return 0.0;
        }
        let [q0, q1, q2] = self.square(outer);
        let [_, half, border] = self.window;
        let high = window(dz.abs(), REACH[0], REACH[1]);
        // The integrals over the angle of w and of w^2: the taper's means are 1/2 and 3/8.
        let one = (2.0 * half + border) * high;
        let two = (2.0 * half + 0.75 * border) * high * high;
        0.5 * left * (2.0 * PI * q0 + q1 * one + q2 * two)
    }

    /// Volume in ml.
    pub fn volume(&self, outer: bool) -> f64 {
        let end = self.half_lengths[usize::from(outer)];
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

    /// Radii in the region's middle, or away from it.
    pub fn radii(&self, region: bool) -> [f64; 2] {
        let w = if region { 1.0 } else { 0.0 };
        let inner = self.inner[0] + w * self.inner[1];
        let outer = (inner * inner + self.section[0] + w * self.section[1]).sqrt();
        [inner, outer]
    }
}

/// The ventricle of a patient over the beat.
#[derive(Clone, Copy, Debug)]
pub struct Beating {
    rest: f64,
    wall: f64,
    long: f64,
    region: Option<(Region, Function)>,
    /// Contraction over that of the healthy heart.
    pub gain: f64,
    /// Stroke volume in ml of the patient's heart in health.
    usual: f64,
}

pub fn check(f: &Function) -> Result<()> {
    if let Some((lo, hi)) = f.ejection
        && !(0.05..=0.85).contains(&lo) | !(0.05..=0.85).contains(&hi) | (lo > hi)
    {
        return refuse(format!(
            "ejection_fraction must lie in [0.05, 0.85], got {lo} to {hi}"
        ));
    }
    let given = match f.region {
        Motion::Share(part) => part,
        Motion::Graded => 0.0,
    };
    for (name, v, lo, hi) in [
        ("cavity", f.cavity, 0.6, 1.6),
        ("wall", f.wall, 0.5, 2.5),
        ("wall_motion", given, -0.5, 1.0),
        ("scar_thickness", f.scar, 0.3, 1.0),
        ("border_deg", f.border_deg, 1.0, 60.0),
    ] {
        if !(lo..=hi).contains(&v) {
            return refuse(format!("{name} must be in [{lo}, {hi}], got {v}"));
        }
    }
    Ok(())
}

impl Beating {
    /// `rest` and `wall` are the drawn radius and thickness; `share` picks the ejection fraction
    /// from its range.
    pub fn new(
        f: &Function,
        (rest, wall): (f64, f64),
        region: Option<Region>,
        share: f64,
    ) -> Result<Self> {
        let mut b = Beating {
            rest: rest * f.cavity,
            wall: wall * f.wall,
            long: LENGTH * f.cavity,
            region: region.map(|r| (r, *f)),
            gain: 1.0,
            usual: 1.0,
        };
        let health = Beating {
            rest,
            wall,
            long: LENGTH,
            region: None,
            ..b
        };
        b.usual = health.stroke();
        if let Some((lo, hi)) = f.ejection {
            let want = lo + (hi - lo) * share;
            let at = |gain: f64| Beating { gain, ..b }.ejection_fraction();
            let (mut low, mut high) = (0.0, MOST);
            if want > at(high) || want < at(low) {
                return refuse(format!(
                    "an ejection fraction of {want:.3} is beyond this ventricle, whose range is \
                     {:.3} to {:.3}",
                    at(low),
                    at(high)
                ));
            }
            for _ in 0..60 {
                let mid = 0.5 * (low + high);
                match at(mid) < want {
                    true => low = mid,
                    false => high = mid,
                }
            }
            b.gain = 0.5 * (low + high);
        }
        Ok(b)
    }

    /// At the contraction `beat`, 0 at end-diastole and 1 at end-systole.
    pub fn at(&self, beat: f64) -> Ventricle {
        let g = self.gain * beat;
        let narrow = |radius: f64, part: f64| radius * (1.0 + (EJECTION - 1.0) * g * part);
        let grown = |area: f64, part: f64| area * (1.0 + SHORTENING * g * part);
        let (r, h) = (self.rest, self.wall);
        let whole = (r + h).powi(2);
        let (inner, section) = (narrow(r, 1.0), grown(whole - r * r, 1.0));
        let (mut e1, mut a1, mut window) = (0.0, 0.0, [0.0, 0.0, 1.0]);
        if let Some((at, f)) = self.region {
            let part = at.part(&f);
            let thick = if at.chronic { f.scar } else { 1.0 };
            // The scar thins from the inside: the outer surface keeps its place at rest.
            let own = r + h * (1.0 - thick);
            e1 = narrow(own, part) - inner;
            a1 = grown(whole - own * own, part) - section;
            window = [at.mid, at.half, f.border_deg.to_radians()];
        }
        // The healthy wall keeps its volume as the ventricle shortens.
        let short = self.long / (1.0 + SHORTENING * g);
        let muscle = whole * (self.long + h) - r * r * self.long;
        let long = (muscle + inner * inner * short) / (inner * inner + section);
        Ventricle {
            inner: [inner, e1],
            section: [section, a1],
            half_lengths: [short, long],
            window,
        }
    }

    /// Volume in ml that a regular beat ejects.
    fn stroke(&self) -> f64 {
        self.at(0.0).volume(false) - self.at(1.0).volume(false)
    }

    pub fn ejection_fraction(&self) -> f64 {
        1.0 - self.at(1.0).volume(false) / self.at(0.0).volume(false)
    }

    /// What a patient's record says of the ventricle at `beat`, `dz` mm from its centre.
    pub fn record(&self, beat: f64, dz: f64) -> Record {
        let (now, rest) = (self.at(beat), self.at(0.0));
        let mut out = Record::new();
        let of = |v: &Ventricle| {
            let mut r = Record::new();
            put(&mut r, "inner_mm", floats(&v.inner));
            put(&mut r, "section_mm2", floats(&v.section));
            put(&mut r, "half_lengths_mm", floats(&v.half_lengths));
            put(&mut r, "volume_ml", Rec::F(v.volume(false)));
            let muscle = v.volume(true) - v.volume(false);
            put(&mut r, "wall_ml", Rec::F(muscle));
            put(&mut r, "area_mm2", Rec::F(v.area(dz, false)));
            Rec::M(r)
        };
        put(&mut out, "beat", Rec::F(beat));
        put(&mut out, "contraction_gain", Rec::F(self.gain));
        put(
            &mut out,
            "ejection_fraction",
            Rec::F(self.ejection_fraction()),
        );
        put(&mut out, "end_diastolic_ml", Rec::F(rest.volume(false)));
        put(
            &mut out,
            "end_systolic_ml",
            Rec::F(self.at(1.0).volume(false)),
        );
        put(&mut out, "stroke_share", Rec::F(self.stroke() / self.usual));
        let motion = self.region.map_or(1.0, |(at, f)| at.part(&f));
        put(&mut out, "wall_motion", Rec::F(motion));
        put(&mut out, "window", floats(&now.window));
        put(&mut out, "reach_mm", floats(&REACH));
        put(&mut out, "rest", of(&rest));
        put(&mut out, "now", of(&now));
        out
    }
}

/// Refuses options that only a heart, or only an infarct, has.
pub fn belongs(spec: &Spec, anatomy: &str, infarct: bool) -> Result<()> {
    let Some(f) = &spec.heart else { return Ok(()) };
    if anatomy != "heart" {
        return refuse(format!(
            "heart is an option of a heart; anatomy is '{anatomy}'"
        ));
    }
    if !infarct && (f.region != Motion::Graded || f.scar != SCAR) {
        return refuse("wall_motion and scar_thickness are those of an infarct".into());
    }
    check(f)
}

#[cfg(test)]
#[path = "ventricle_tests.rs"]
mod tests;
