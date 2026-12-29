//! The analytic brain: an axial head at the level of the lateral ventricles. x is left-right,
//! y anterior (negative) to posterior, z inferior (negative) to superior, origin at the head's
//! centre in the reference slice. Shape and folding ranges are assumptions.

use super::before::Before;
use super::detail::{self, GYRI, TRUE_SHAPE};
use super::draw::{Draws, Record, floats, put};
use super::late::DURA;
use super::shape::{ANY, Con, Scene, mask};
use super::sizes::Sizes;
use super::tissue::*;
use super::true_brain::{self, Drawn};
use super::{Spec, head};

/// Every tissue inside the skull.
pub const INTRACRANIAL: [u8; 8] = [CSF, CORTEX, DEEP, WHITE, VENTRICLE, CB_GREY, CB_WHITE, DURA];

/// An in-plane ellipse with a z extent: `(x, y, z, ax, ay, az, rot)`.
#[derive(Clone, Copy)]
pub struct Ell {
    pub c: [f64; 3],
    pub a: [f64; 3],
    pub rot: f64,
}

impl Ell {
    pub fn inside(&self) -> Con {
        Con::In {
            c: self.c,
            a: self.a,
            rot: self.rot,
        }
    }

    /// The boundary point at parameter `phi` of the section at height `z`, and the outward
    /// normal there; `None` where the plane misses the ellipsoid.
    pub fn boundary(&self, phi: f64, z: f64) -> Option<([f64; 2], [f64; 2])> {
        let h = (z - self.c[2]) / self.a[2];
        if h * h >= 1.0 {
            return None;
        }
        let k = (1.0 - h * h).sqrt();
        let (cs, sn) = (self.rot.cos(), self.rot.sin());
        let turn = |u: f64, v: f64| [u * cs - v * sn, u * sn + v * cs];
        let p = turn(k * self.a[0] * phi.cos(), k * self.a[1] * phi.sin());
        let n = turn(phi.cos() / self.a[0], phi.sin() / self.a[1]);
        let len = n[0].hypot(n[1]);
        Some((
            [self.c[0] + p[0], self.c[1] + p[1]],
            [n[0] / len, n[1] / len],
        ))
    }
}

pub struct Brain {
    /// Semi-axes of the pial surface and of the inner skull.
    pub pial: [f64; 3],
    pub inner_skull: [f64; 3],
    pub ventricles: Vec<Ell>,
    pub cerebellum: Ell,
    /// The cerebellum lies below the ventricles, not on the reference slice.
    pub low: bool,
    pub hippocampi: Option<[Ell; 2]>,
}

impl Brain {
    /// The height, mm, of the slice that shows the cerebellum.
    pub fn fossa(&self) -> f64 {
        if self.low {
            self.cerebellum.c[2] + 5.0
        } else {
            0.0
        }
    }
}

pub(super) fn ell(x: f64, y: f64, z: f64, a: [f64; 3], rot_deg: f64) -> Ell {
    Ell {
        c: [x, y, z],
        a,
        rot: rot_deg.to_radians(),
    }
}

/// Half the height of the scalp, mm. It gives the inner skull the 1.41 l that the mean of the sexes has inside it
/// (`demographics.py`, 10.1002/brb3.3619); the length and the width are those of the drawn head.
pub(super) const TOP: f64 = 72.1;

/// The widest that the draw, age and disease together make the ventricles: the largest draw at the largest
/// size a caller may give. Wider ones would reach the cortex.
const WIDEST: f64 = 1.35 * 2.0;

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    (spec, before): (&Spec, Before),
    sizes: Sizes,
) -> Brain {
    let loss = before.loss;
    let (sx, sy) = (dr.range(0.95, 1.05), dr.range(0.95, 1.05));
    let (sx, sy) = (sx * sizes.head, sy * sizes.head);
    let vent = (dr.range(0.8, 1.35) * sizes.ventricles * loss.ventricle).min(WIDEST);
    // In plane, what does not follow `sx` and `sy` follows the size of a child's head; along z the grid does.
    let g = sizes.inner;
    let thickness = dr.range(2.6, 3.4) * loss.cortex * g;
    let depth = dr.range(0.09, 0.13) * loss.sulcus;
    let sulci = (dr.range(18.0, 25.0)).floor();
    let phase = dr.range(0.0, std::f64::consts::TAU);
    if detail::has(spec, TRUE_SHAPE) {
        let drawn = Drawn {
            scale: [sx, sy],
            vent,
            inner: g,
            thickness,
            phase,
        };
        return true_brain::build(scene, record, spec, (&drawn, &loss, sizes));
    }
    let axes = |d: f64| [(76.0 - d) * sx, (96.0 - d) * sy, TOP - d];
    let (scalp, skull, inner, pial) = (axes(0.0), axes(5.0), axes(11.0), axes(13.0 + loss.sunk));
    let pial = pial.map(|a| a * sizes.brain);
    let whole = |a: [f64; 3]| Con::In {
        c: [0.0; 3],
        a,
        rot: 0.0,
    };
    scene.paint(FAT, ANY, vec![whole(scalp)]);
    scene.paint(BONE, mask(&[FAT]), vec![whole(skull)]);
    scene.paint(CSF, mask(&[BONE]), vec![whole(inner)]);

    // The pial surface has narrow sulci, the white surface broad ones, so grey matter lines them.
    let gyri = detail::has(spec, GYRI);
    let folded = |a: [f64; 3], depth: f64, sharp: f64| match gyri {
        true => Con::Gyri {
            c: [0.0; 3],
            a,
            depth: 1.5 * depth,
            count: sulci,
            phase,
            sharp,
        },
        false => Con::Folded {
            c: [0.0; 3],
            a,
            depth,
            count: sulci,
            phase,
            sharp,
        },
    };
    scene.paint(CORTEX, mask(&[CSF]), vec![folded(pial, depth, 16.0)]);
    let white: [f64; 3] = std::array::from_fn(|i| pial[i] - thickness);
    scene.paint(
        WHITE,
        mask(&[CORTEX]),
        vec![folded(white, depth * 1.15, 3.0)],
    );

    // Interhemispheric fissure, anterior and posterior to the corpus callosum.
    for (sign, y0) in [(-1.0, 32.0 * sy), (1.0, 44.0 * sy)] {
        for (half, tissue, over) in [
            (4.0 * g, CORTEX, mask(&[WHITE])),
            (1.1 * g, CSF, mask(&[CORTEX, WHITE])),
        ] {
            scene.paint(
                tissue,
                over,
                vec![
                    Con::Half {
                        nx: 1.0,
                        ny: 0.0,
                        d: half,
                    },
                    Con::Half {
                        nx: -1.0,
                        ny: 0.0,
                        d: half,
                    },
                    Con::Half {
                        nx: 0.0,
                        ny: -sign,
                        d: -y0,
                    },
                ],
            );
        }
    }
    // Sylvian fissures.
    for side in [-1.0, 1.0] {
        let x = side * 0.76 * pial[0];
        let lining = ell(x, -6.0 * g, 0.0, [19.0 * g, 5.0 * g, 25.0], side * -18.0);
        scene.paint(CORTEX, mask(&[WHITE]), vec![lining.inside()]);
        let slit = ell(
            x + side * 3.0 * g,
            -7.0 * g,
            0.0,
            [18.0 * g, 1.4 * g, 22.0],
            side * -18.0,
        );
        scene.paint(CSF, mask(&[CORTEX, WHITE]), vec![slit.inside()]);
    }
    // Thalami, caudate heads, lentiform nuclei.
    let w = mask(&[WHITE]);
    for side in [-1.0, 1.0] {
        for e in [
            ell(
                side * 10.5 * sx,
                9.0 * g,
                1.0,
                [9.0 * g, 14.0 * g, 13.0],
                side * -20.0,
            ),
            ell(
                side * 14.0 * vent.sqrt() * g,
                -17.0 * g,
                4.0,
                [5.0 * g, 9.5 * g, 13.0],
                0.0,
            ),
            ell(
                side * 25.0 * sx,
                -4.0 * g,
                0.0,
                [7.5 * g, 17.0 * g, 13.0],
                side * -22.0,
            ),
        ] {
            scene.paint(DEEP, w, vec![e.inside()]);
        }
    }

    // Cerebellum behind and below, separated from the cerebrum by a CSF cleft.
    let cerebellum = ell(0.0, 57.0 * sy, -30.0, [50.0 * sx, 30.0 * sy, 37.0], 0.0);
    let grow = |e: &Ell, d: f64| {
        ell(
            e.c[0],
            e.c[1],
            e.c[2],
            [e.a[0] + d, e.a[1] + d, e.a[2] + d],
            0.0,
        )
    };
    let tissue_of_cerebrum = mask(&[CORTEX, WHITE, DEEP, CSF]);
    scene.paint(
        CSF,
        tissue_of_cerebrum,
        vec![grow(&cerebellum, 1.5).inside()],
    );
    let folia = |e: &Ell, depth: f64, count: f64, sharp: f64| Con::Folded {
        c: e.c,
        a: e.a,
        depth,
        count,
        phase,
        sharp,
    };
    scene.paint(
        CB_GREY,
        mask(&[CSF]),
        vec![folia(&cerebellum, 0.05, 30.0, 6.0)],
    );
    let arbor = folia(&grow(&cerebellum, -5.0), 0.3, 9.0, 2.0);
    scene.paint(CB_WHITE, mask(&[CB_GREY]), vec![arbor]);
    let stem = ell(0.0, 25.0 * sy, -24.0, [13.0 * g, 12.0 * g, 30.0], 0.0);
    scene.paint(
        CSF,
        mask(&[WHITE, DEEP, CB_GREY, CB_WHITE]),
        vec![grow(&stem, 1.2).inside()],
    );
    scene.paint(CB_WHITE, mask(&[CSF]), vec![stem.inside()]);

    // Frontal horns, atria with occipital horns, third ventricle.
    let mut ventricles = Vec::new();
    for side in [-1.0, 1.0] {
        let [front, back] = loss.horns;
        ventricles.push(ell(
            side * 7.5 * vent * g,
            -20.0 * g,
            3.0,
            [4.0 * vent * front * g, 14.0 * vent.sqrt() * g, 18.0],
            side * -20.0,
        ));
        ventricles.push(ell(
            side * 19.0 * vent.sqrt() * g,
            30.0 * g,
            3.0,
            [4.8 * vent * back * g, 13.0 * vent.sqrt() * g, 18.0],
            side * -30.0,
        ));
    }
    ventricles.push(ell(
        0.0,
        4.0 * g,
        0.0,
        [1.6 * vent * g, 10.0 * g, 14.0],
        0.0,
    ));
    let over = mask(&[WHITE, DEEP, CORTEX, CSF, CB_GREY, CB_WHITE]);
    for v in &ventricles {
        scene.paint(VENTRICLE, over, vec![v.inside()]);
    }

    let hippocampi = head::wants_hippocampi(spec)
        .then(|| head::hippocampi(scene, record, spec, ([sx, sy], vent, loss.hippocampus, g)));
    if head::wants_air(spec) {
        head::face(scene, [sx, sy]);
        head::air(scene, record, spec.seed, [sx, sy]);
    }

    put(record, "pial_semi_axes_mm", floats(&pial));
    put(record, "head_semi_axes_mm", floats(&scalp));
    put(
        record,
        "cortex_thickness_mm",
        super::draw::Rec::F(thickness),
    );
    put(record, "ventricle_scale", super::draw::Rec::F(vent));
    put(record, "sulcal_depth_fraction", super::draw::Rec::F(depth));
    put(record, "sulcus_count", super::draw::Rec::I(sulci as i64));
    Brain {
        pial,
        inner_skull: inner,
        ventricles,
        cerebellum,
        low: false,
        hippocampi,
    }
}
