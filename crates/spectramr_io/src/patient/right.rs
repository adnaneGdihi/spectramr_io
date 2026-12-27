//! The right ventricle of a heart whose left one has a function. Nothing leaks between the two, so
//! both eject the same volume in every beat: its ellipse is as wide as the volume the left one has
//! left it asks for. Its cavity is the part of the ellipsoid outside the wall of the left ventricle.

use super::heart::LENGTH;
use super::refuse;
use super::ventricle::Beating;
use super::wall::Ventricle;
use crate::core::error::Result;
use std::f64::consts::PI;

/// Its centre from that of the left ventricle, and its radii in the plane of the slice, mm.
pub const HUB: [f64; 2] = [-28.0, -4.0];
pub const RADII: [f64; 2] = [34.0, 33.0];
/// Ejection fraction in health, the middle of 0.57 +- 0.08 in men and 0.60 +- 0.07 in women
/// (Kawel-Boehm 2020, table 10); a drawn size of 0.9 to 1.1 goes with 0.685 to 0.485.
const EJECTS: f64 = 0.585;
/// The largest, the upper reference limit in women: beyond it the ventricle is wider at rest.
const AT_MOST: f64 = 0.74;
/// Share of its blood that stays in the strongest beats of a rhythm.
pub const STAYS: f64 = 0.02;
/// Heights over half the ventricle and rays around the left one.
const HEIGHTS: usize = 16;
const RAYS: usize = 72;

pub struct Right {
    rest_ml: f64,
    pub rest_mm: [f64; 3],
}

impl Right {
    /// `size` is the drawn one, 1 on average.
    pub fn new(left: &Beating, size: f64) -> Self {
        let health = left.usual / (EJECTS + 1.0 - size);
        let rest_ml = health.max(left.stroke() / AT_MOST);
        let rest_mm = widened(&left.at(0.0), LENGTH, rest_ml);
        Right { rest_ml, rest_mm }
    }

    /// Volume in ml at the contraction `beat` of the left ventricle.
    pub fn volume(&self, left: &Beating, beat: f64) -> f64 {
        let ejected = left.at(0.0).volume(false) - left.at(beat).volume(false);
        (self.rest_ml - ejected).max(STAYS * self.rest_ml)
    }

    /// Radii and half-length, mm; it shortens as much as the left one (an assumption).
    pub fn at(&self, left: &Beating, beat: f64) -> [f64; 3] {
        let (was, now) = (left.at(0.0), left.at(beat));
        let long = LENGTH * now.healthy.half_lengths[0] / was.healthy.half_lengths[0];
        widened(&now, long, self.volume(left, beat))
    }
}

/// A ray in a plane across the ventricle: the height over the half-length, the sine and cosine of its angle seen from
/// the left ventricle, and the outer radius of that one's wall there, mm.
type Ray = [f64; 4];

/// Of the ellipse `k` times as wide as [`RADII`], the difference of the squared radii between which the `ray` is in it
/// and outside the left ventricle.
fn squares(k: f64, [share, s, c, wall]: Ray) -> f64 {
    let [a, b] = RADII.map(|r| k * r);
    let p = (c / a).powi(2) + (s / b).powi(2);
    let q = c * HUB[0] / (a * a) + s * HUB[1] / (b * b);
    let left = 1.0 - share * share - (HUB[0] / a).powi(2) - (HUB[1] / b).powi(2);
    let root = (q * q + p * left).max(0.0).sqrt();
    let [near, far] = [q - root, q + root].map(|r| (r / p).max(wall));
    far * far - near * near
}

/// The angle of ray `k` of `rays`.
fn ray_angle(k: usize, rays: usize) -> f64 {
    2.0 * PI * (k as f64 + 0.5) / rays as f64
}

/// The ellipsoid with the half-length `long` whose part outside the ventricle `left` holds `want` ml.
fn widened(left: &Ventricle, long: f64, want: f64) -> [f64; 3] {
    let rays: Vec<Ray> = (0..HEIGHTS)
        .flat_map(|i| (0..RAYS).map(move |k| ((i as f64 + 0.5) / HEIGHTS as f64, k)))
        .map(|(share, k)| {
            let angle = ray_angle(k, RAYS);
            let (s, c) = angle.sin_cos();
            [share, s, c, left.outer(angle, share * long)]
        })
        .collect();
    let k = width(&rays, HEIGHTS, long, want);
    [k * RADII[0], k * RADII[1], long]
}

/// How many times as wide as [`RADII`] it is: `rays` are spread evenly over the angle and, `heights` of them, half the length.
fn width(rays: &[Ray], heights: usize, long: f64, want: f64) -> f64 {
    let held = |k: f64| -> f64 {
        let sum: f64 = rays.iter().map(|&ray| squares(k, ray)).sum();
        // Half of the squares over the angle, over both halves of the length, in ml.
        sum * long / heights as f64 * 2.0 * PI / (rays.len() / heights) as f64 * 1e-3
    };
    // The volume grows with the width: the false position, with the end that stays halved.
    let (mut low, mut high) = (0.05, 1.5);
    while held(high) < want {
        high *= 1.5;
    }
    let (mut under, mut over) = (held(low) - want, held(high) - want);
    let mut k = high;
    for _ in 0..60 {
        k = (low * over - high * under) / (over - under);
        let off = held(k) - want;
        if off.abs() < 1e-4 * want {
            break;
        }
        if off < 0.0 {
            (low, under, over) = (k, off, 0.5 * over);
        } else {
            (high, over, under) = (k, off, 0.5 * under);
        }
    }
    k
}

/// Sections in mm^2 of the cavity at the heights `z`, mm, of the ellipsoid of half-length `long` that holds `want` ml.
/// `walls` ray by ray are the outer radii of the left ventricle: first at `heights` heights evenly spread over
/// half the length, then at each of `z`.
pub fn sections(
    long: f64,
    want: f64,
    heights: usize,
    z: &[f64],
    walls: &[f64],
) -> Result<Vec<f64>> {
    let rows = heights + z.len();
    if heights == 0 || walls.is_empty() || !walls.len().is_multiple_of(rows) {
        return refuse(format!("{} radii do not fill {rows} heights", walls.len()));
    }
    if !(long > 0.0 && want > 0.0 && (long * want).is_finite()) {
        return refuse(format!("a ventricle of {long} mm cannot hold {want} ml"));
    }
    let count = walls.len() / rows;
    let share = |i: usize| match i.checked_sub(heights) {
        None => (i as f64 + 0.5) / heights as f64,
        Some(i) => z[i] / long,
    };
    let rays: Vec<Ray> = walls
        .iter()
        .enumerate()
        .map(|(i, &wall)| {
            let (s, c) = ray_angle(i % count, count).sin_cos();
            [share(i / count), s, c, wall]
        })
        .collect();
    let (half, whole) = rays.split_at(heights * count);
    let k = width(half, heights, long, want);
    let area = |rays: &[Ray]| rays.iter().map(|&r| squares(k, r)).sum::<f64>() * PI / count as f64;
    Ok(whole.chunks_exact(count).map(area).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sections_hold_the_volume_that_is_asked_for() {
        // Without a left ventricle in its way, the whole ellipsoid counts.
        let z: Vec<f64> = (0..400).map(|i| -46.0 + 0.23 * (i as f64 + 0.5)).collect();
        let area = sections(46.0, 120.0, 16, &z, &vec![0.0; 72 * 416]).unwrap();
        let held = area.iter().sum::<f64>() * 0.23 * 1e-3;
        assert!((held - 120.0).abs() < 0.5, "{held}");
    }

    #[test]
    fn radii_that_do_not_fit_are_refused() {
        for (long, want, heights, count) in [
            (46.0, 120.0, 2, 7),
            (46.0, 120.0, 0, 8),
            (0.0, 120.0, 2, 8),
            (46.0, f64::NAN, 2, 8),
        ] {
            assert!(sections(long, want, heights, &[0.0, 1.0], &vec![0.0; count]).is_err());
        }
    }
}
