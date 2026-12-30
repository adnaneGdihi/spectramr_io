//! The abdomen as a volume: the order in which its parts are painted, and where its diseases find them.

use super::change::Change;
use super::kidney::{self, Kidney};
use super::liver::{self, Size, Upper};
use super::wall::{self, Build};
use super::{ABDOMEN_DRAWS, above, below, gut, pancreas, pelvis, rod, spine};
use crate::patient::abdomen::Abdomen;
use crate::patient::body::*;
use crate::patient::draw::{Block, Draws, Rec, Record, floats, put};
use crate::patient::shape::{ANY, Con, Scene, mask};
use crate::patient::tissue::*;
use crate::patient::{Phase, Spec, detail};

/// What the diseases of an abdomen need to know of it.
pub struct Organs {
    pub build: Build,
    pub breath: Breath,
    pub kidneys: [Kidney; 2],
    pub upper: Upper,
    /// Factor on the lengths of the organs.
    pub organ: f64,
    /// The same patient at end-expiration, on which lesions are placed: their place must not depend on the phase.
    pub rest: Scene,
    /// The kidneys and the gallbladder there.
    pub rest_kidneys: [Kidney; 2],
}

/// What a seed gives an abdomen; the first six are those of the plain one, so that both show the same person.
#[derive(Clone, Copy)]
struct Drawn {
    size: f64,
    fat: f64,
    organ: f64,
    breathing: f64,
    gas: f64,
    kidneys: f64,
    spleen: f64,
    pancreas: f64,
    /// The size of the pelvis of the same person.
    pelvis: f64,
    joined: bool,
}

impl Drawn {
    fn new(dr: &mut Draws, spec: &Spec) -> Self {
        let mut own = Draws::own(spec.seed, ABDOMEN_DRAWS);
        Drawn {
            size: dr.range(0.94, 1.06),
            fat: dr.range(12.0, 26.0),
            organ: dr.range(0.93, 1.05),
            breathing: dr.range(6.0, 15.0),
            gas: dr.range(0.0, 0.5),
            kidneys: own.range(0.95, 1.05),
            spleen: own.range(0.9, 1.1),
            pancreas: own.range(0.93, 1.07),
            pelvis: pelvis::size(&mut Draws::new(spec.seed, Block::Anatomy)),
            joined: detail::has(spec, detail::JOINED),
        }
    }
}

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    z: f64,
    phase: Phase,
    spec: &Spec,
    change: &Change,
) -> Abdomen {
    let drawn = Drawn::new(dr, spec);
    let breath = Breath::new(drawn.breathing, phase);
    let (kidneys, upper, build) = paint(scene, &drawn, &breath, change, Some(z));
    let still = Breath::new(drawn.breathing, Phase::default());
    let mut rest = Scene::default();
    // A disease lies in one place, with a thorax above or without.
    let alone = Drawn {
        joined: false,
        ..drawn
    };
    let (rest_kidneys, _, _) = paint(&mut rest, &alone, &still, change, None);
    let s = drawn.size;
    let liver = breath.carry([-74.0 * s, -8.0 * s, 10.0], 1.0);
    let middle = pancreas::course(s, &breath)[2];
    put(record, "body_size", Rec::F(s));
    put(record, "subcutaneous_fat_mm", Rec::F(drawn.fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "liver_centre_mm", floats(&liver));
    put(record, "pancreas_centre_mm", floats(&middle));
    put(
        record,
        "gallbladder_centre_mm",
        floats(&upper.gallbladder.c),
    );
    for (k, name) in kidneys.iter().zip(["right", "left"]) {
        let key = format!("kidney_{name}_centre_mm");
        put(record, &key, floats(&k.pose.c));
    }
    put(record, "kidney_semi_axes_mm", floats(&kidneys[0].axes));
    Abdomen {
        liver,
        liver_axes: [60.0 * drawn.organ, 58.0 * drawn.organ, 80.0],
        organs: Some(Box::new(Organs {
            build,
            breath,
            kidneys,
            upper,
            organ: drawn.organ,
            rest,
            rest_kidneys,
        })),
    }
}

/// Everything from the skin inwards. What is painted first keeps its place, but for the kidneys, which press into
/// the liver and the spleen. The scene is for the height `z`, or for all.
fn paint(
    scene: &mut Scene,
    d: &Drawn,
    breath: &Breath,
    change: &Change,
    z: Option<f64>,
) -> ([Kidney; 2], Upper, Build) {
    let s = d.size;
    let b = Build {
        size: s,
        fat: d.fat,
        lift: breath.lift(),
        joined: d.joined,
    };
    if b.joined && z.is_some_and(|z| z >= wall::ABOVE_JOINT) {
        // The thorax goes on from here with all but the organs.
        scene.paint(FAT, ANY, vec![b.shell(0.0)]);
    } else {
        frame(scene, &b, d.pelvis, breath);
    }
    let size = Size {
        organ: d.organ,
        spleen: d.organ * d.spleen,
    };
    let upper = liver::draw(scene, &b, breath, &size, change);
    let kidneys = kidney::draw(scene, s, d.organ * d.kidneys, change.kidneys, breath);
    let free = mask(&[FAT]);
    for k in &kidneys {
        for part in kidney::drain(k, s, 1.0) {
            scene.paint(URINE, free, vec![part]);
        }
        let hilum = k.at([-0.95 * k.axes[0], 0.0, 4.0]);
        // Artery and vein, the left vein in front of the aorta.
        let (artery, vein) = match k.side < 0.0 {
            true => ([-14.0, 31.0 * s, -4.0], [-19.0, 17.0, -8.0]),
            false => ([15.0, 20.0, -4.0], [24.0, 5.0 * s, -6.0]),
        };
        scene.paint(BLOOD, free, vec![rod(artery, hilum, [2.6, 2.4])]);
        scene.paint(
            BLOOD,
            free,
            vec![rod(vein, k.at([-0.95 * k.axes[0], -7.0, 0.0]), [3.8, 3.4])],
        );
    }
    let front = rod([24.0, 5.0 * s, -6.0], [-13.0, 5.0 * s, -8.0], [2.6, 2.6]);
    scene.paint(BLOOD, free, vec![front]);
    kidney::adrenals(scene, s, breath);
    pancreas::draw(scene, s, d.organ * d.pancreas, breath);
    gut::draw(scene, &b, breath, d.gas);
    (kidneys, upper, b)
}

/// The wall, the bones, the muscles along them and the trunks of the great vessels.
fn frame(scene: &mut Scene, b: &Build, pelvis: f64, breath: &Breath) {
    let depth = spine::DEPTH * b.size;
    wall::draw(scene, b);
    if !b.joined {
        wall::chest(scene, b, breath);
    }
    spine::draw(scene, b.size, depth);
    spine::flanks(scene, b.size, depth, b.joined);
    if b.joined {
        let f = pelvis::Frame {
            size: pelvis,
            fat: b.fat,
            lift: b.lift,
            up: pelvis::BELOW,
            joined: true,
        };
        pelvis::upper(scene, &f);
    } else {
        crests(scene, b);
    }
    trunks(scene, b.size, b.joined);
}

/// The bowel of the abdomen of `spec` in its joined pelvis, whose heights lie `up` higher.
pub fn bowel_below(scene: &mut Scene, spec: &Spec, cavity: Con, breath: &Breath, up: f64) {
    let d = Drawn::new(&mut Draws::new(spec.seed, Block::Anatomy), spec);
    gut::below(scene, d.size, cavity, breath, d.gas, up);
}

/// Aorta and vena cava down to their forks, then the common iliac vessels.
/// Those of a `joined` abdomen go on in its pelvis.
fn trunks(scene: &mut Scene, size: f64, joined: bool) {
    let free = mask(&[FAT, MYOCARDIUM, LUNG]);
    let forks = match joined {
        true => [pelvis::AORTA[2] - 2.0, pelvis::CAVA[2] - 2.0],
        false => [-112.0, -124.0],
    };
    let aorta = vec![column(9.0, 18.0, 9.0, 9.0), above(forks[0])];
    let cava = vec![
        column(-15.0, 20.0, 11.0, 9.0),
        above(forks[1]),
        below(118.0),
    ];
    scene.paint(BLOOD, free, aorta);
    scene.paint(BLOOD, free, cava);
    if joined {
        return;
    }
    for (from, x, radii) in [
        ([9.0, 18.0, -110.0], 50.0, [6.5, 5.5]),
        ([9.0, 18.0, -110.0], -40.0, [6.5, 5.5]),
        ([-15.0, 21.0, -122.0], 42.0, [7.5, 6.5]),
        ([-15.0, 21.0, -122.0], -52.0, [7.5, 6.5]),
    ] {
        let to = [x * size, 22.0 * size, -180.0];
        scene.paint(BLOOD, free, vec![rod(from, to, radii)]);
    }
}

/// The upper part of both iliac wings, with the gluteal and iliac muscles on them.
fn crests(scene: &mut Scene, b: &Build) {
    let s = b.size;
    for side in [-1.0, 1.0] {
        let c = [side * 106.0 * s, 30.0 * s, -166.0];
        pelvis::wing(scene, c, side, s, b.shell(b.fat + 2.0));
    }
}
