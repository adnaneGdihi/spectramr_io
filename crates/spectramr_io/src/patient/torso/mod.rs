//! The abdomen and the pelvis as volumes: organs that begin, end and turn along z, drawn when a spec asks for the
//! detail `true_shape` or `joined`, or a disease lies in one of them. Axes are those of `super::body`: x to the patient's left,
//! y to the back, z to the head. Lengths and places are assumptions, judged by the volumes they give.

pub mod abdomen;
pub mod change;
pub mod female;
mod gut;
mod hepatic;
mod kidney;
mod limbs;
mod liver;
pub mod male;
mod pancreas;
mod pelvis;
mod renal;
mod spine;
pub mod tissues;
mod uterine;
mod wall;

pub use hepatic::{
    cirrhosis, gallstones, haemangioma, metastases, pancreatic_cancer, splenomegaly,
};
pub use male::hyperplasia;
pub use renal::{cancer as renal_cancer, cyst, hydronephrosis, polycystic};
pub use uterine::{endometrial_cancer, fibroid, ovarian_cyst};

use super::draw::{Draws, Rec, Record, floats, put};
use super::shape::{Con, Prim, Scene, mask};
use super::tissue::{BONE, MARROW};

type P = [f64; 3];

/// Where the parts of one body meet, mm: how far a prostate lies below the reference slice of an abdomen, how far a uterus
/// lies above that prostate, and the height above the abdomen from which a thorax goes on. `connected_body` takes them.
pub fn body_heights() -> (f64, f64, f64) {
    (pelvis::BELOW, female::UP, wall::JOINT)
}

/// The blocks of a patient's draws that shape an abdomen and a pelvis.
const ABDOMEN_DRAWS: u64 = super::detail::DRAWS + 16;
const PELVIS_DRAWS: u64 = super::detail::DRAWS + 17;

fn rod(from: P, to: P, radii: [f64; 2]) -> Con {
    Con::Rod { from, to, radii }
}

/// `z >= at`.
fn above(at: f64) -> Con {
    Con::Plane {
        n: [0.0, 0.0, -1.0],
        d: -at,
    }
}

/// `z <= at`.
fn below(at: f64) -> Con {
    Con::Plane {
        n: [0.0, 0.0, 1.0],
        d: at,
    }
}

fn add(a: P, b: P) -> P {
    std::array::from_fn(|i| a[i] + b[i])
}

/// The point a share `t` of the way from `a` to `b`.
fn between(a: P, b: P, t: f64) -> P {
    std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
}

/// Where an organ lies and how it is turned.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub c: P,
    q: P,
}

impl Pose {
    /// Its own z axis along `long`, after a turn of `spin` rad about that axis.
    fn new(c: P, long: P, spin: f64) -> Self {
        let size = long.iter().map(|v| v * v).sum::<f64>().sqrt();
        let [x, y, z] = long.map(|v| v / size);
        // The half-way quaternion from the z axis to `long`; `long` never points straight down.
        let w = (0.5 * (1.0 + z)).max(1e-12).sqrt();
        let (ax, ay) = (-y / (2.0 * w), x / (2.0 * w));
        let (sn, cs) = (0.5 * spin).sin_cos();
        let q = [ax * cs + ay * sn, ay * cs - ax * sn, w * sn];
        let sign = if w * cs < 0.0 { -1.0 } else { 1.0 };
        Pose {
            c,
            q: q.map(|v| sign * v),
        }
    }

    /// The place of the point `p` of its own axes.
    pub fn at(&self, p: P) -> P {
        let [x, y, z] = self.q;
        let w = (1.0 - (x * x + y * y + z * z)).max(0.0).sqrt();
        let s = [
            y * p[2] - z * p[1] + w * p[0],
            z * p[0] - x * p[2] + w * p[1],
            x * p[1] - y * p[0] + w * p[2],
        ];
        [
            self.c[0] + p[0] + 2.0 * (y * s[2] - z * s[1]),
            self.c[1] + p[1] + 2.0 * (z * s[0] - x * s[2]),
            self.c[2] + p[2] + 2.0 * (x * s[1] - y * s[0]),
        ]
    }

    /// The ellipsoid of semi-axes `a` about the point `p` of its own axes.
    fn solid(&self, p: P, a: P) -> Con {
        Con::Turned {
            c: self.at(p),
            a,
            q: self.q,
            within: true,
        }
    }

    fn outside(&self, p: P, a: P) -> Con {
        Con::Turned {
            c: self.at(p),
            a,
            q: self.q,
            within: false,
        }
    }

    fn rod(&self, from: P, to: P, radii: [f64; 2]) -> Con {
        rod(self.at(from), self.at(to), radii)
    }
}

/// Bone with marrow in it: `form` gives its shape, that many mm inside its surface.
fn bone(scene: &mut Scene, over: u64, rim: f64, form: impl Fn(f64) -> Vec<Con>) {
    scene.paint(BONE, over, form(0.0));
    scene.paint(MARROW, mask(&[BONE]), form(rim));
}

/// A lesion that also changes the tissue it lies in.
fn grow(scene: &mut Scene, tissue: u8, state: u8, over: &[u8], cons: Vec<Con>) {
    scene.push(Prim {
        tissue: Some(tissue),
        state: Some(state),
        over: mask(over),
        cons,
    });
}

/// A ball of `radius` about a point of `host` in the resting scene `rest`, found in the box of half-widths `a`
/// about `c`, whose surface lies in `host` for a share of at least `held`, away from the balls of `taken`.
fn place(
    draws: &mut Draws,
    rest: &Scene,
    host: &[u8],
    (c, a): (P, P),
    (radius, held): (f64, f64),
    taken: &[(P, f64)],
) -> Option<P> {
    let own = |p: P| mask(host) & 1 << rest.eval(p).0 != 0;
    const AROUND: usize = 14;
    for _ in 0..3000 {
        let p = std::array::from_fn(|i| c[i] + a[i] * draws.range(-1.0, 1.0));
        let far = |q: &(P, f64)| {
            let d: f64 = (0..3).map(|i| (p[i] - q.0[i]).powi(2)).sum();
            d.sqrt() > radius + q.1
        };
        if !taken.iter().all(far) || !own(p) {
            continue;
        }
        let inside = (0..AROUND)
            .filter(|&i| {
                // Points spread evenly over the ball.
                let up = 1.0 - (2.0 * i as f64 + 1.0) / AROUND as f64;
                let (sn, cs) = (2.399_963 * i as f64).sin_cos();
                let flat = (1.0 - up * up).sqrt() * radius;
                own(add(p, [flat * cs, flat * sn, up * radius]))
            })
            .count();
        if inside as f64 >= held * AROUND as f64 {
            return Some(p);
        }
    }
    None
}

/// The names of the two sides, that of negative x first.
const SIDES: [&str; 2] = ["right", "left"];

/// The record of one round lesion.
fn note(record: &mut Record, severity: f64, radius: f64, c: P) {
    put(record, "severity", Rec::F(severity));
    put(record, "diameter_mm", Rec::F(2.0 * radius));
    put(record, "centre_mm", floats(&c));
}
