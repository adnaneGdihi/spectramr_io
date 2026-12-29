//! A brain whose parts lie where they do in a head (detail `true_shape`): two hemispheres with deep folds, the
//! cerebellum and the brain stem below them, one system of ventricles, the falx and the tentorium, the eyes.
//! It takes the size, the ventricles and the cortex that the plain brain of the seed has. Places are those of a
//! head in the axes of `brain.rs`; every shape is an assumption, made to give the volumes of
//! 10.3389/fnagi.2014.00264 (406 people of 75 years) for the parts below the cortex.

use super::atrophy::Loss;
use super::body::{outside, solid};
use super::brain::{Brain, Ell, TOP, ell};
use super::detail::TRUE_SHAPE;
use super::draw::{Rec, Record, floats, put};
use super::late::DURA;
use super::shape::{ANY, Con, Scene, mask, turn};
use super::sizes::Sizes;
use super::tissue::*;
use super::{Spec, head, true_base};

/// What the seed has drawn of the head.
pub(super) struct Drawn {
    pub scale: [f64; 2],
    pub vent: f64,
    pub inner: f64,
    pub thickness: f64,
    pub phase: f64,
}

/// Waves of the folds around the sphere, depth of the deepest sulci and half their width, mm.
const WAVES: f64 = 25.0;
const DEEP_MM: f64 = 23.0;
const GAP: f64 = 0.6;
/// A part on both sides: its centre and semi-axes on the positive side, and its turn in plane in degrees.
type Pair = ([f64; 3], [f64; 3], f64);

/// Places in the head of one patient.
pub(super) struct Frame {
    pub scale: [f64; 2],
    pub g: f64,
}

impl Frame {
    pub fn at(&self, side: f64, [x, y, z]: [f64; 3]) -> [f64; 3] {
        [side * x * self.scale[0], y * self.scale[1], z]
    }

    pub fn semi(&self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        [x * self.g, y * self.g, z]
    }

    pub fn part(&self, side: f64, (c, a, rot): Pair) -> Ell {
        let [x, y, z] = self.at(side, c);
        ell(x, y, z, self.semi(a), side * rot)
    }

    pub fn rod(&self, side: f64, from: [f64; 3], to: [f64; 3], radii: [f64; 2]) -> Con {
        Con::Rod {
            from: self.at(side, from),
            to: self.at(side, to),
            radii: radii.map(|r| r * self.g),
        }
    }
}

pub(super) const SIDES: [f64; 2] = [-1.0, 1.0];

fn across(half: f64) -> [Con; 2] {
    [1.0, -1.0].map(|nx| Con::Half {
        nx,
        ny: 0.0,
        d: half,
    })
}

/// The part above `z`.
pub(super) fn above(z: f64) -> Con {
    Con::Plane {
        n: [0.0, 0.0, -1.0],
        d: -z,
    }
}

/// The part `d` mm above the floor of the skull, which rises over the orbits.
fn over_floor(d: f64) -> Con {
    const N: [f64; 3] = [0.0, -0.4327, -0.9015];
    Con::Plane { n: N, d: 49.4 - d }
}

pub(super) fn build(
    scene: &mut Scene,
    record: &mut Record,
    spec: &Spec,
    (drawn, loss, sizes): (&Drawn, &Loss, Sizes),
) -> Brain {
    let f = Frame {
        scale: drawn.scale,
        g: drawn.inner,
    };
    let [sx, sy] = f.scale;
    let round = |x: f64, y: f64, z: f64| [(76.0 - x) * sx, (96.0 - y) * sy, TOP - z];
    let scalp = round(0.0, 0.0, 0.0);
    let whole = |a: [f64; 3]| vec![solid([0.0; 3], a)];
    scene.paint(FAT, ANY, whole(scalp));
    head::face(scene, f.scale);
    // Thin at the temples, thick at the brow and the back; marrow between two tables.
    let inner = round(9.5, 13.0, 11.0);
    let head_tissue = mask(&[FAT, MUSCLE]);
    scene.paint(BONE, head_tissue, whole(round(5.0, 5.5, 5.0)));
    scene.paint(MARROW, mask(&[BONE]), whole(round(6.4, 7.2, 6.4)));
    scene.paint(BONE, mask(&[MARROW]), whole(round(8.2, 11.0, 9.4)));
    let fossa = f.at(1.0, [0.0, 37.0, -37.0]);
    let basin = |d: f64| solid(fossa, [53.0 * sx + d, 31.0 * sy + d, 27.0 + d]);
    scene.paint(BONE, head_tissue, vec![basin(4.0)]);
    let bony = mask(&[BONE, MARROW]);
    scene.paint(
        CSF,
        bony,
        vec![solid([0.0; 3], inner), over_floor(0.0), above(-48.0)],
    );
    scene.paint(CSF, bony, vec![basin(0.0)]);

    let pial = inner.map(|a| (a - 2.0 - loss.sunk) * sizes.brain);
    let t = drawn.thickness;
    let gap = GAP * loss.sulcus.powi(2);
    folded(scene, [CSF, CORTEX, WHITE], ([0.0; 3], pial), t, |half| {
        (WAVES, drawn.phase, half + gap, DEEP_MM)
    });
    midline(scene, &f, t);
    sylvian(scene, &f, t, gap);
    deep_grey(scene, &f, drawn.vent);
    let cerebellum = true_base::below(scene, &f, drawn.phase, t);
    let ventricles = true_base::water(scene, &f, drawn.vent, loss.horns);
    let hippocampi = head::hippocampi(
        scene,
        record,
        spec,
        (f.scale, drawn.vent, loss.hippocampus, f.g),
    );
    for side in SIDES {
        let amygdala = f.part(side, ([22.0, -20.0, -20.0], [6.5, 7.0, 7.0], 0.0));
        scene.paint(DEEP, mask(&[WHITE, CORTEX]), vec![amygdala.inside()]);
    }
    if head::wants_air(spec) {
        head::air(scene, record, spec.seed, f.scale);
    }
    true_base::eyes(scene, &f);

    put(record, "pial_semi_axes_mm", floats(&pial));
    put(record, "head_semi_axes_mm", floats(&scalp));
    put(record, "cortex_thickness_mm", Rec::F(t));
    put(record, "ventricle_scale", Rec::F(drawn.vent));
    put(record, "sulcal_depth_mm", Rec::F(DEEP_MM));
    put(record, "shape", Rec::S(TRUE_SHAPE.into()));
    Brain {
        pial,
        inner_skull: inner,
        ventricles,
        cerebellum,
        low: true,
        hippocampi: Some(hippocampi),
    }
}

/// `[_, grey, white]` over the first tissue: a folded body whose grey matter is `t` thick. `of` gives the waves,
/// the phase, half the width and the depth of the clefts of a surface that lies so many mm inside.
fn folded(
    scene: &mut Scene,
    [under, grey, white]: [u8; 3],
    (c, a): ([f64; 3], [f64; 3]),
    t: f64,
    of: impl Fn(f64) -> (f64, f64, f64, f64),
) {
    for (tissue, over, d) in [(grey, under, 0.0), (white, grey, t)] {
        let (waves, phase, half, depth) = of(d);
        let cleft = Con::Cleft {
            c,
            a: a.map(|v| v - d),
            waves,
            phase,
            half,
            depth,
        };
        let over_bone = [over_floor(1.0 + d), above(-47.0 + d)];
        scene.paint(
            tissue,
            mask(&[over]),
            [vec![cleft], over_bone.into()].concat(),
        );
    }
}

/// The fissure between the hemispheres down to the corpus callosum, its cortex and the falx in it.
fn midline(scene: &mut Scene, f: &Frame, t: f64) {
    let bridge = |d: f64| outside(f.at(1.0, [0.0, 2.0, -4.0]), [1e6, 38.0 * f.g + d, 28.0 + d]);
    for (tissue, over, half, d) in [
        (CORTEX, mask(&[WHITE]), 1.2 + t, 0.0),
        (CSF, mask(&[WHITE, CORTEX]), 1.2, 0.0),
    ] {
        let [l, r] = across(half * f.g);
        scene.paint(tissue, over, vec![bridge(d), l, r]);
    }
    let [l, r] = across(0.6 * f.g);
    let falx = vec![bridge(9.0), l, r, above(-22.0)];
    scene.paint(DURA, mask(&[CSF]), falx);
}

/// The Sylvian fissure from the side of the brain inwards, and the insula at its end.
fn sylvian(scene: &mut Scene, f: &Frame, t: f64, gap: f64) {
    for (tissue, over, d) in [
        (CORTEX, mask(&[WHITE]), t),
        (CSF, mask(&[WHITE, CORTEX]), 0.0),
    ] {
        for side in SIDES {
            let half = gap + 0.6 + d;
            let sheet = |c: [f64; 3], a: [f64; 3], q: [f64; 3]| Con::Turned {
                c: f.at(side, c),
                a,
                q,
                within: true,
            };
            let island = sheet(
                [38.5, -7.0, 0.0],
                [half, 21.0 * f.g + d, 14.0 + d],
                turn([0.0, 0.0, 1.0], side * -0.1),
            );
            // It rises backwards.
            let slit = sheet(
                [54.0, -4.0, 0.0],
                [17.0 * f.g + d, 30.0 * f.g + d, half],
                turn([1.0, 0.0, 0.0], 0.35),
            );
            scene.paint(tissue, over, vec![island]);
            scene.paint(tissue, over, vec![slit]);
        }
    }
}

/// Thalamus, caudate, putamen and pallidum; the white matter between them is the internal capsule.
fn deep_grey(scene: &mut Scene, f: &Frame, vent: f64) {
    const PARTS: [Pair; 3] = [
        ([11.0, 6.0, 1.0], [8.6, 15.0, 10.5], -22.0),
        ([27.0, -6.0, -1.0], [5.2, 17.5, 11.8], -13.0),
        ([19.5, -3.0, -3.0], [3.8, 10.0, 8.5], -28.0),
    ];
    let host = mask(&[WHITE]);
    let wide = vent.sqrt();
    for side in SIDES {
        for part in PARTS {
            scene.paint(DEEP, host, vec![f.part(side, part).inside()]);
        }
        let caudate = f.part(side, ([12.5 * wide, -20.0, 5.0], [5.5, 10.0, 10.5], -10.0));
        scene.paint(DEEP, host, vec![caudate.inside()]);
        let tail = f.rod(
            side,
            [14.0 * wide, -12.0, 13.0],
            [20.5 * wide, 21.0, 15.0],
            [3.4, 1.8],
        );
        scene.paint(DEEP, host, vec![tail]);
    }
}
