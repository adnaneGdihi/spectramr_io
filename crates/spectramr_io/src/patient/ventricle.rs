//! The left ventricle as two nested ellipsoids whose wall may move differently in one region: how far
//! it contracts for an ejection fraction, the territory of an infarct that moves less, and the volumes
//! that follow. Without a [`Function`] the heart is that of `super::heart` alone.
//!
//! The two shapes and how one passes into the other are in `super::wall`.

use super::draw::{Rec, Record, floats, put};
use super::heart::{EJECTION, LENGTH, LESION, SHORTENING};
use super::wall::{Moving, Shape, Ventricle};
use super::{Spec, refuse};
use crate::core::error::Result;

/// The strongest contraction, over that of the healthy ventricle: the cavity radius falls to 0.46.
const MOST: f64 = 1.5;
/// Thickness of a chronic scar over that of the wall, unless given (an assumption).
pub const SCAR: f64 = 0.6;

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
    /// Thickness over that of the wall at rest; `None` is 1, or the scar's where chronic.
    pub thick: Option<f64>,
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

    /// Half the height in mm that the lesion, oedema included, holds in the wall at rest: where the
    /// ellipsoid that `super::heart` paints it with leaves the wall's inner surface.
    fn height(&self, inner: f64, outer: f64, long: f64) -> f64 {
        let share = if self.chronic { self.depth } else { 1.0 };
        let radius = inner + share * (outer - inner);
        let fall = (outer / LESION).powi(2) - (inner / long).powi(2);
        ((radius * radius - inner * inner) / fall).sqrt().min(long)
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
    pub usual: f64,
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

    /// The shape at the contraction `g` of a ventricle whose cavity rests at the radius `own`: that of
    /// the healthy one, or of one as thin as a scar.
    fn shape(&self, g: f64, own: f64) -> Shape {
        let (r, whole) = (self.rest, (self.rest + self.wall).powi(2));
        let narrow = 1.0 + (EJECTION - 1.0) * g;
        let grown = 1.0 + SHORTENING * g;
        // The healthy wall keeps its volume as the ventricle shortens.
        let short = self.long / grown;
        let (inner, section) = (r * narrow, (whole - r * r) * grown);
        let muscle = whole * (self.long + self.wall) - r * r * self.long;
        let long = (muscle + inner * inner * short) / (inner * inner + section);
        Shape {
            inner: own * narrow,
            section: (whole - own * own) * grown,
            half_lengths: [short, long],
        }
    }

    /// At the contraction `beat`, 0 at end-diastole and 1 at end-systole.
    pub fn at(&self, beat: f64) -> Ventricle {
        let g = self.gain * beat;
        let region = self.region.map(|(at, f)| {
            let usual = if at.chronic { f.scar } else { 1.0 };
            let thick = at.thick.unwrap_or(usual);
            // The scar thins from the inside: the outer surface keeps its place at rest.
            let own = self.rest + self.wall * (1.0 - thick);
            let (outer, border) = (self.rest + self.wall, f.border_deg.to_radians());
            Moving {
                rest: self.shape(0.0, own),
                full: self.shape(g, own),
                part: at.part(&f),
                window: [at.mid, at.half, border],
                // Along the ventricle the border is as wide as around it, in the middle of the wall.
                reach: [
                    at.height(own, outer, self.long),
                    border * (self.rest + 0.5 * self.wall),
                ],
            }
        });
        Ventricle {
            healthy: self.shape(g, self.rest),
            region,
        }
    }

    /// Volume in ml that a regular beat ejects.
    pub fn stroke(&self) -> f64 {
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
            let full = v.region.map_or(v.healthy, |m| m.full);
            let mut r = Record::new();
            put(&mut r, "inner_mm", floats(&[v.healthy.inner, full.inner]));
            let sections = [v.healthy.section, full.section];
            put(&mut r, "section_mm2", floats(&sections));
            put(&mut r, "half_lengths_mm", floats(&v.healthy.half_lengths));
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
        let whole = (1.0, [0.0, 0.0, 1.0], [0.0, 1.0]);
        let (part, window, reach) = now.region.map_or(whole, |m| (m.part, m.window, m.reach));
        put(&mut out, "wall_motion", Rec::F(part));
        put(&mut out, "window", floats(&window));
        put(&mut out, "reach_mm", floats(&reach));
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
