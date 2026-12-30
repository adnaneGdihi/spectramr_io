//! The scene a patient is drawn from: primitives painted in order over (tissue, lesion state).
//! It is held as the flat float64 table both backends evaluate (`backend/cuda/patient/patient.cu`
//! repeats [`Scene::eval`]); positions are mm, x the readout axis, y the phase axis, z the slice.

use super::tissue::N_TISSUE;
use std::f64::consts::{PI, TAU};

/// Constraints a primitive can AND together.
pub const MAXC: usize = 5;
/// float64 per constraint: its kind and ten parameters.
pub(super) const CON: usize = 11;
/// Where the constraints of a primitive begin: after its tissue, its state, the low and the high 32 bits of the
/// set of tissues it paints over, and its constraint count.
pub(super) const HEAD: usize = 5;
/// float64 per primitive.
pub const ROW: usize = HEAD + MAXC * CON;

/// One inequality on a point.
#[derive(Clone, Copy, Debug)]
pub enum Con {
    /// Inside the ellipsoid of centre `c` and semi-axes `a`, turned by `rot` rad in plane.
    In {
        c: [f64; 3],
        a: [f64; 3],
        rot: f64,
    },
    Out {
        c: [f64; 3],
        a: [f64; 3],
        rot: f64,
    },
    /// `nx x + ny y <= d`.
    Half {
        nx: f64,
        ny: f64,
        d: f64,
    },
    /// Inside an ellipsoid whose rim is folded `count` times, `depth` of the radius deep;
    /// a larger `sharp` narrows the folds.
    Folded {
        c: [f64; 3],
        a: [f64; 3],
        depth: f64,
        count: f64,
        phase: f64,
        sharp: f64,
    },
    /// [`Con::Folded`] whose folds wander along z, part and join, and differ in depth, with shallower ones
    /// between them. `count` must be whole, or the folds do not close.
    Gyri {
        c: [f64; 3],
        a: [f64; 3],
        depth: f64,
        count: f64,
        phase: f64,
        sharp: f64,
    },
    /// Inside a solid round `c` of half-length `az`, whose squared radius in the plane of `c` is
    /// `square[0] + square[1] w + square[2] w^2`. `window` is `(mid, half, border)` in rad: `w` is 1
    /// within `half` of the angle `mid` and falls to 0 by a cosine over `border`.
    Wall {
        c: [f64; 3],
        az: f64,
        square: [f64; 3],
        window: [f64; 3],
    },
    /// Inside (or, not `within`, outside) an ellipsoid turned in space by the unit quaternion `(sqrt(1 - |q|^2), q)`,
    /// of [`turn`].
    Turned {
        c: [f64; 3],
        a: [f64; 3],
        q: [f64; 3],
        within: bool,
    },
    /// Within a radius of the segment from `from` to `to` that runs evenly from `radii[0]` to `radii[1]`.
    Rod {
        from: [f64; 3],
        to: [f64; 3],
        radii: [f64; 2],
    },
    /// `|x / ax|^power + |y / ay|^power <= 1` about `c`, with semi-axes that change along z: `a (1 + s w + t w^2)`,
    /// `w` the height above `c` in units of 100 mm. `along` is `[sx, tx, sy, ty]`.
    Loft {
        c: [f64; 3],
        a: [f64; 2],
        along: [f64; 4],
        power: f64,
    },
    /// `n . p <= d`.
    Plane {
        n: [f64; 3],
        d: f64,
    },
    /// Inside an ellipsoid cut by winding clefts of one width, `2 half` mm, that go up to `depth` mm deep: the lines
    /// where a sum of waves over the directions from `c` is zero ([`super::cleft`]).
    Cleft {
        c: [f64; 3],
        a: [f64; 3],
        waves: f64,
        phase: f64,
        half: f64,
        depth: f64,
    },
}

/// The quaternion of [`Con::Turned`] for a turn by `angle` rad about `axis`, right-handed.
pub fn turn(axis: [f64; 3], angle: f64) -> [f64; 3] {
    let size = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let half = 0.5 * angle.sin().atan2(angle.cos());
    axis.map(|v| v / size * half.sin())
}

/// The quaternion of [`Con::Turned`] whose three axes lie along the unit vectors `u`, `v` and `u x v`.
pub fn frame(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let w = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let size = |a: f64, b: f64, c: f64| 0.5 * (1.0 + a - b - c).max(0.0).sqrt();
    let real = 0.5 * (1.0 + u[0] + v[1] + w[2]).max(0.0).sqrt();
    if real > 1e-6 {
        return [v[2] - w[1], w[0] - u[2], u[1] - v[0]].map(|d| 0.25 * d / real);
    }
    // A half turn: only the axis is left, with the signs of the first component that is not 0.
    let x = size(u[0], v[1], w[2]);
    let y = size(v[1], u[0], w[2]);
    let z = size(w[2], u[0], v[1]);
    let sign = |x: f64| if x < 0.0 { -1.0 } else { 1.0 };
    match x > 1e-6 {
        true => [x, y * sign(u[1]), z * sign(u[2])],
        false => [0.0, y, z * sign(v[2])],
    }
}

impl Con {
    fn encode(&self) -> [f64; CON] {
        match *self {
            Con::In { c, a, rot } => [
                0.,
                c[0],
                c[1],
                c[2],
                a[0],
                a[1],
                a[2],
                rot.cos(),
                rot.sin(),
                0.,
                0.,
            ],
            Con::Out { c, a, rot } => [
                1.,
                c[0],
                c[1],
                c[2],
                a[0],
                a[1],
                a[2],
                rot.cos(),
                rot.sin(),
                0.,
                0.,
            ],
            Con::Half { nx, ny, d } => [2., nx, ny, d, 0., 0., 0., 0., 0., 0., 0.],
            Con::Folded {
                c,
                a,
                depth,
                count,
                phase,
                sharp,
            } => [
                3., c[0], c[1], c[2], a[0], a[1], a[2], depth, count, phase, sharp,
            ],
            Con::Gyri {
                c,
                a,
                depth,
                count,
                phase,
                sharp,
            } => [
                5., c[0], c[1], c[2], a[0], a[1], a[2], depth, count, phase, sharp,
            ],
            Con::Wall {
                c,
                az,
                square: [q0, q1, q2],
                window: [mid, half, border],
            } => [4., c[0], c[1], c[2], q0, q1, az, q2, mid, half, border],
            Con::Turned { c, a, q, within } => {
                let out = f64::from(!within);
                [
                    6., c[0], c[1], c[2], a[0], a[1], a[2], q[0], q[1], q[2], out,
                ]
            }
            Con::Rod { from, to, radii } => [
                7., from[0], from[1], from[2], to[0], to[1], to[2], radii[0], radii[1], 0., 0.,
            ],
            Con::Loft {
                c,
                a,
                along: [sx, tx, sy, ty],
                power,
            } => [8., c[0], c[1], c[2], a[0], a[1], sx, tx, sy, ty, power],
            Con::Plane { n, d } => [9., n[0], n[1], n[2], d, 0., 0., 0., 0., 0., 0.],
            Con::Cleft {
                c,
                a,
                waves,
                phase,
                half,
                depth,
            } => [
                10., c[0], c[1], c[2], a[0], a[1], a[2], waves, phase, half, depth,
            ],
        }
    }
}

fn holds(k: &[f64], p: [f64; 3]) -> bool {
    if k[0] == 2.0 {
        return k[1] * p[0] + k[2] * p[1] <= k[3];
    }
    if k[0] == 9.0 {
        return k[1] * p[0] + k[2] * p[1] + k[3] * p[2] <= k[4];
    }
    let d = [p[0] - k[1], p[1] - k[2], p[2] - k[3]];
    if k[0] == 10.0 {
        return super::cleft::holds(k, d);
    }
    if k[0] >= 6.0 {
        return holds_in_space(k, d);
    }
    let z = d[2] / k[6];
    if k[0] == 3.0 {
        let (u, v) = (d[0] / k[4], d[1] / k[5]);
        let th = v.atan2(u);
        let w = (k[8] * th + k[9] + 0.8 * (3.0 * th + k[9]).sin()).cos();
        let fold = (0.5 * (1.0 + w)).powf(k[10]);
        let edge = 1.0 - k[7] * fold;
        return u * u + v * v + z * z <= edge * edge;
    }
    if k[0] == 5.0 {
        let (u, v) = (d[0] / k[4], d[1] / k[5]);
        let th = v.atan2(u);
        let bend =
            1.6 * (2.0 * th + k[9] + 4.0 * z).sin() + 1.1 * (5.0 * th - k[9] + 7.0 * z).sin();
        let along = k[8] * th + k[9] + bend;
        let fold = (0.5 * (1.0 + along.cos())).powf(k[10]);
        let small = (0.5 * (1.0 + (2.0 * along + 2.0 * z).cos())).powf(k[10]);
        let deep = 0.7 + 0.3 * (3.0 * th + 5.0 * z - k[9]).sin();
        let edge = 1.0 - k[7] * (deep * fold).max(0.45 * small);
        return u * u + v * v + z * z <= edge * edge;
    }
    if k[0] == 4.0 {
        let mut square = k[4];
        if k[5] != 0.0 || k[7] != 0.0 {
            let mut off = d[1].atan2(d[0]) - k[8];
            off = (off - TAU * (off / TAU).round()).abs();
            let w = if off <= k[9] {
                1.0
            } else if off >= k[9] + k[10] {
                0.0
            } else {
                0.5 * (1.0 + (PI * (off - k[9]) / k[10]).cos())
            };
            square += w * (k[5] + w * k[7]);
        }
        return d[0] * d[0] + d[1] * d[1] <= square * (1.0 - z * z);
    }
    let u = (d[0] * k[7] + d[1] * k[8]) / k[4];
    let v = (d[1] * k[7] - d[0] * k[8]) / k[5];
    (u * u + v * v + z * z <= 1.0) == (k[0] == 0.0)
}

/// [`holds`] of the kinds that turn, taper or change along z, at `d` from the first point of the constraint.
fn holds_in_space(k: &[f64], d: [f64; 3]) -> bool {
    if k[0] == 6.0 {
        // The point in the frame of the ellipsoid: turned back.
        let [x, y, z] = [-k[7], -k[8], -k[9]];
        let w = (1.0 - (x * x + y * y + z * z)).max(0.0).sqrt();
        let s = [
            y * d[2] - z * d[1] + w * d[0],
            z * d[0] - x * d[2] + w * d[1],
            x * d[1] - y * d[0] + w * d[2],
        ];
        let u = (d[0] + 2.0 * (y * s[2] - z * s[1])) / k[4];
        let v = (d[1] + 2.0 * (z * s[0] - x * s[2])) / k[5];
        let t = (d[2] + 2.0 * (x * s[1] - y * s[0])) / k[6];
        return (u * u + v * v + t * t <= 1.0) == (k[10] == 0.0);
    }
    if k[0] == 7.0 {
        let e = [k[4] - k[1], k[5] - k[2], k[6] - k[3]];
        let long = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        let along = d[0] * e[0] + d[1] * e[1] + d[2] * e[2];
        let t = if long > 0.0 {
            (along / long).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let o = [d[0] - t * e[0], d[1] - t * e[1], d[2] - t * e[2]];
        let r = k[7] + t * (k[8] - k[7]);
        return o[0] * o[0] + o[1] * o[1] + o[2] * o[2] <= r * r;
    }
    let w = d[2] / 100.0;
    let ax = k[4] * (1.0 + w * (k[6] + w * k[7]));
    let ay = k[5] * (1.0 + w * (k[8] + w * k[9]));
    if ax <= 0.0 || ay <= 0.0 {
        return false;
    }
    let (u, v) = (d[0] / ax, d[1] / ay);
    if k[10] == 2.0 {
        return u * u + v * v <= 1.0;
    }
    u.abs().powf(k[10]) + v.abs().powf(k[10]) <= 1.0
}

/// A primitive: where every constraint holds and the tissue there is in `over`, set the tissue
/// and/or the lesion state.
#[derive(Clone, Debug)]
pub struct Prim {
    pub tissue: Option<u8>,
    pub state: Option<u8>,
    pub over: u64,
    pub cons: Vec<Con>,
}

/// Every tissue. A row holds the set as two numbers of 32 bits.
pub const ANY: u64 = u64::MAX;
const _: () = assert!(N_TISSUE <= 64);

/// The bit set of `tissues`.
pub fn mask(tissues: &[u8]) -> u64 {
    tissues.iter().fold(0, |m, &t| m | 1 << t)
}

/// The set of tissues that `row` paints over.
pub fn painted_over(row: &[f64]) -> u64 {
    row[2] as u64 | (row[3] as u64) << 32
}

/// A radial displacement of the anatomy around `centre`: `amp` mm at radius `radius`, decaying to
/// zero `width` mm further out. It moves unlesioned primitives only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Warp {
    pub centre: [f64; 3],
    pub radius: f64,
    pub amp: f64,
    pub width: f64,
}

impl Warp {
    pub fn flat(&self) -> [f64; 6] {
        let c = self.centre;
        [c[0], c[1], c[2], self.radius, self.amp, self.width]
    }

    /// Where the tissue that was at `p` lies now: the inverse of [`Warp::source`], by damped steps.
    pub(super) fn carried(&self, p: [f64; 3]) -> [f64; 3] {
        (0..80).fold(p, |now, _| {
            let from = self.source(now);
            std::array::from_fn(|i| now[i] + 0.5 * (p[i] - from[i]))
        })
    }

    /// Where the tissue now at `p` came from.
    fn source(&self, p: [f64; 3]) -> [f64; 3] {
        if self.amp == 0.0 {
            return p;
        }
        let d: [f64; 3] = std::array::from_fn(|i| p[i] - self.centre[i]);
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let u = if r < self.radius {
            self.amp * r / self.radius
        } else if r < self.radius + self.width {
            let t = 1.0 - (r - self.radius) / self.width;
            self.amp * t * t
        } else {
            0.0
        };
        if u == 0.0 {
            return p;
        }
        std::array::from_fn(|i| p[i] - d[i] / r * u)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub rows: Vec<f64>,
    pub warp: Warp,
}

impl Scene {
    pub fn push(&mut self, p: Prim) {
        assert!(
            p.cons.len() <= MAXC,
            "a primitive holds at most {MAXC} constraints"
        );
        let id = |v: Option<u8>| v.map_or(-1.0, f64::from);
        let mut row = [0.0; ROW];
        row[..HEAD].copy_from_slice(&[
            id(p.tissue),
            id(p.state),
            f64::from(p.over as u32),
            f64::from((p.over >> 32) as u32),
            p.cons.len() as f64,
        ]);
        for (i, c) in p.cons.iter().enumerate() {
            row[HEAD + i * CON..HEAD + (i + 1) * CON].copy_from_slice(&c.encode());
        }
        self.rows.extend_from_slice(&row);
    }

    /// Paint `tissue` over the tissues of `over`.
    pub fn paint(&mut self, tissue: u8, over: u64, cons: Vec<Con>) {
        self.push(Prim {
            tissue: Some(tissue),
            state: None,
            over,
            cons,
        });
    }

    /// Keep what is painted so far of `tissues`, and the inside of the skull, where it is under a [`Warp`]: such a
    /// row paints the healthy state, and only rows without a state are displaced.
    pub fn hold(&mut self, tissues: &[u8]) {
        let bone = mask(&[super::tissue::BONE]);
        for row in self.rows.as_chunks_mut::<ROW>().0 {
            let kept = row[0] >= 0.0 && tissues.contains(&(row[0] as u8));
            if row[1] < 0.0 && (kept || painted_over(row) & bone != 0) {
                row[1] = 0.0;
            }
        }
    }

    /// `(tissue, state)` at `p`.
    pub fn eval(&self, p: [f64; 3]) -> (u8, u8) {
        let q = self.warp.source(p);
        let (mut tissue, mut state) = (0u8, 0u8);
        for row in self.rows.as_chunks::<ROW>().0 {
            if painted_over(row) & (1 << tissue) == 0 {
                continue;
            }
            let at = if row[1] < 0.0 { q } else { p };
            let n = row[4] as usize;
            if !(0..n).all(|i| holds(&row[HEAD + i * CON..HEAD + (i + 1) * CON], at)) {
                continue;
            }
            if row[0] >= 0.0 {
                tissue = row[0] as u8;
            }
            if row[1] >= 0.0 {
                state = row[1] as u8;
            }
        }
        (tissue, state)
    }
}

#[cfg(test)]
#[path = "shape_tests.rs"]
mod tests;
