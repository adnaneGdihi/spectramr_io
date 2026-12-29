//! The scene a patient is drawn from: primitives painted in order over (tissue, lesion state).
//! It is held as the flat float64 table both backends evaluate (`backend/cuda/patient/patient.cu`
//! repeats [`Scene::eval`]); positions are mm, x the readout axis, y the phase axis, z the slice.

use super::tissue::N_TISSUE;
use std::f64::consts::{PI, TAU};

/// Constraints a primitive can AND together.
pub const MAXC: usize = 5;
/// float64 per constraint: its kind and ten parameters.
const CON: usize = 11;
/// float64 per primitive: tissue, state, paintable-tissue mask, constraint count, constraints.
pub const ROW: usize = 4 + MAXC * CON;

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
        }
    }
}

fn holds(k: &[f64], p: [f64; 3]) -> bool {
    if k[0] == 2.0 {
        return k[1] * p[0] + k[2] * p[1] <= k[3];
    }
    let d = [p[0] - k[1], p[1] - k[2], p[2] - k[3]];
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

/// A primitive: where every constraint holds and the tissue there is in `over`, set the tissue
/// and/or the lesion state.
#[derive(Clone, Debug)]
pub struct Prim {
    pub tissue: Option<u8>,
    pub state: Option<u8>,
    pub over: u64,
    pub cons: Vec<Con>,
}

/// Every tissue. A mask is stored as a float64, which holds 53 bits.
pub const ANY: u64 = (1 << 53) - 1;
const _: () = assert!(N_TISSUE <= 53);

/// The bit set of `tissues`.
pub fn mask(tissues: &[u8]) -> u64 {
    tissues.iter().fold(0, |m, &t| m | 1 << t)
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
        row[..4].copy_from_slice(&[
            id(p.tissue),
            id(p.state),
            p.over as f64,
            p.cons.len() as f64,
        ]);
        for (i, c) in p.cons.iter().enumerate() {
            row[4 + i * CON..4 + (i + 1) * CON].copy_from_slice(&c.encode());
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

    /// `(tissue, state)` at `p`.
    pub fn eval(&self, p: [f64; 3]) -> (u8, u8) {
        let q = self.warp.source(p);
        let (mut tissue, mut state) = (0u8, 0u8);
        for row in self.rows.as_chunks::<ROW>().0 {
            if row[2] as u64 & (1 << tissue) == 0 {
                continue;
            }
            let at = if row[1] < 0.0 { q } else { p };
            let n = row[3] as usize;
            if !(0..n).all(|i| holds(&row[4 + i * CON..4 + (i + 1) * CON], at)) {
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
