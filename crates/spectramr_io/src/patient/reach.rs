//! Which rows of a scene can paint a slice and a line of it, so that a scene of many solids costs what lies there.
//! In doubt a row stays: leaving one out must not change a cell.

use super::shape::{CON, HEAD, ROW, Scene};

/// From and to in y, mm; everything, and what reaches nowhere.
type Span = (f64, f64);
const ALL: Span = (f64::NEG_INFINITY, f64::INFINITY);
const NONE: Span = (f64::INFINITY, f64::NEG_INFINITY);
/// A rim in mm, and as a share of a squared length, for the rounding of `holds`.
const RIM: f64 = 1e-6;

/// `|y - c| <= sqrt(square)`; an axis without an end may give no number.
fn about(c: f64, square: f64) -> Span {
    if square.is_nan() {
        return ALL;
    }
    if square < -RIM {
        return NONE;
    }
    let half = square.max(0.0).sqrt() + RIM;
    (c - half, c + half)
}

/// The half extent along the axes y and z of the ellipsoid `a` turned by the vector part `q` of a quaternion.
fn extent(a: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 2] {
    let w = (1.0 - (x * x + y * y + z * z)).max(0.0).sqrt();
    let turned = [
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    turned.map(|r| (0..3).map(|i| (r[i] * a[i]).powi(2)).sum::<f64>().sqrt())
}

/// Where in y the constraint `k` can hold at the height `z`.
fn span(k: &[f64; CON], z: f64) -> Span {
    let up = (z - k[3]) / k[6];
    match k[0] as u8 {
        0 => {
            let (a, b) = (k[4] * k[8], k[5] * k[7]);
            about(k[2], (1.0 + RIM - up * up) * (a * a + b * b))
        }
        // A negative depth folds outwards.
        3 | 5 => {
            let edge = (1.0 - k[7]).max(1.0);
            about(k[2], (edge * edge + RIM - up * up) * k[5] * k[5])
        }
        // Beyond its ends a negative square would hold.
        4 if up.abs() <= 1.0 || k[4] + k[5].min(0.0) + k[7].min(0.0) >= 0.0 => {
            let square = k[4] + k[5].max(0.0) + k[7].max(0.0);
            about(k[2], square * (1.0 + RIM - up * up))
        }
        6 if k[10] == 0.0 => {
            let [y, high] = extent([k[4], k[5], k[6]], [k[7], k[8], k[9]]);
            if (z - k[3]).abs() > high + RIM {
                return NONE;
            }
            about(k[2], y * y)
        }
        7 => {
            let r = k[7].max(k[8]) + RIM;
            if z < k[3].min(k[6]) - r || z > k[3].max(k[6]) + r {
                return NONE;
            }
            (k[2].min(k[5]) - r, k[2].max(k[5]) + r)
        }
        8 => {
            let w = (z - k[3]) / 100.0;
            let half = k[5] * (1.0 + w * (k[8] + w * k[9]));
            about(k[2], half * half.abs())
        }
        // The clefts only take away.
        10 => about(k[2], (1.0 + RIM - up * up) * k[5] * k[5]),
        2 if k[1] == 0.0 => below(k[2], k[3]),
        9 if k[1] == 0.0 => below(k[2], k[4] - k[3] * z),
        _ => ALL,
    }
}

/// `n y <= d`.
fn below(n: f64, d: f64) -> Span {
    if n == 0.0 {
        return if d >= -RIM { ALL } else { NONE };
    }
    let at = d / n;
    let rim = RIM * (1.0 + 1.0 / n.abs());
    if n > 0.0 {
        (f64::NEG_INFINITY, at + rim)
    } else {
        (at - rim, f64::INFINITY)
    }
}

/// Where in y each row of `scene` can paint at the height `z`; a warp moves points, so with one that is everywhere.
fn spans(scene: &Scene, z: f64) -> Vec<Span> {
    let rows = scene.rows.as_chunks::<ROW>().0.iter();
    rows.map(|row| {
        if scene.warp.amp != 0.0 {
            return ALL;
        }
        let cons = &row[HEAD..HEAD + row[4] as usize * CON];
        cons.as_chunks::<CON>().0.iter().fold(ALL, |s, k| {
            let own = span(k, z);
            (s.0.max(own.0), s.1.min(own.1))
        })
    })
    .collect()
}

/// `scene` without the rows that cannot paint the slice at `z`.
pub fn slice(scene: Scene, z: f64) -> Scene {
    let mut near = Lines::new(&scene, z);
    near.keep(|s| s.0 <= s.1);
    near.line
}

/// The scene of one line of a slice after the other.
pub struct Lines<'a> {
    scene: &'a Scene,
    spans: Vec<Span>,
    line: Scene,
}

impl<'a> Lines<'a> {
    pub fn new(scene: &'a Scene, z: f64) -> Self {
        let line = Scene {
            rows: Vec::with_capacity(scene.rows.len()),
            warp: scene.warp,
        };
        Lines {
            scene,
            spans: spans(scene, z),
            line,
        }
    }

    fn keep(&mut self, near: impl Fn(&Span) -> bool) {
        self.line.rows.clear();
        let rows = self.scene.rows.as_chunks::<ROW>().0;
        for (row, _) in rows.iter().zip(&self.spans).filter(|(_, s)| near(s)) {
            self.line.rows.extend_from_slice(row);
        }
    }

    /// The rows that can paint the line at `y`, in their order.
    pub fn at(&mut self, y: f64) -> &Scene {
        self.keep(|s| s.0 <= y && y <= s.1);
        &self.line
    }
}

#[cfg(test)]
#[path = "reach_tests.rs"]
mod tests;
