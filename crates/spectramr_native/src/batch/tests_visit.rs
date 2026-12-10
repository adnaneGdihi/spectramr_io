use super::visit::{Draw, corner, crops};
use crate::core::error::Result;
use crate::rng::scope::DrawKey;
use crate::sample::array::Array;
use crate::sample::subject::{Entry, Subject};
use crate::sample::{Domain, Image, Kind};
use crate::transforms::stage::{Stage, StageCtx};
use std::sync::Mutex;

fn cube(side: usize) -> Subject<'static> {
    let n = side * side * side;
    let v: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let image = Image::held(
        Array::owned(&[1, side, side, side], v).unwrap(),
        [[0.0; 4]; 4],
        Kind::Scalar,
        Domain::Image,
    )
    .unwrap();
    Subject::new(vec![("t1".into(), Entry::Image(image))]).unwrap()
}

fn ctx() -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "patch:0".into(),
    };
    StageCtx::new(Ok(key), 0, 1)
}

/// Records the bounds it was built with instead of cropping.
struct Seen<'a>(&'a Mutex<Vec<[usize; 6]>>, [usize; 6]);

impl Stage for Seen<'_> {
    fn apply(&self, _: &mut Subject<'_>, _: &mut StageCtx) -> Result<()> {
        self.0.lock().unwrap().push(self.1);
        Ok(())
    }
}

#[test]
fn uniform_patches_crop_their_drawn_corner_in_draw_order() {
    let d = Draw {
        kind: "UniformSampler",
        size: [2, 3, 4],
    };
    let seen = Mutex::new(Vec::new());
    let mut c = ctx();
    let out = crops(&d, &cube(6), 5, None, &mut c, |b| Seen(&seen, b)).unwrap();
    let mut again = ctx();
    let mut last = 0;
    for (p, b) in out.iter().zip(seen.lock().unwrap().iter()) {
        let ini = corner(&d, [6; 3], None, &mut again).unwrap();
        for a in 0..3 {
            assert_eq!(p.location[a], ini[a] as i64);
            assert_eq!(p.location[a + 3], (ini[a] + d.size[a]) as i64);
            assert_eq!((b[2 * a], b[2 * a + 1]), (ini[a], 6 - ini[a] - d.size[a]));
        }
        assert!(p.draws > last);
        last = p.draws;
    }
    assert_eq!(out.len(), 5);
    assert_eq!(c.draws, again.draws);
}

#[test]
fn a_weighted_centre_less_half_the_patch_is_the_corner_and_must_fit() {
    let d = Draw {
        kind: "WeightedSampler",
        size: [2, 2, 2],
    };
    let at = (3 * 6 + 3) * 6 + 3;
    let cdf: Vec<f64> = (0..216).map(|i| if i < at { 0.0 } else { 1.0 }).collect();
    assert_eq!(
        corner(&d, [6; 3], Some(&cdf), &mut ctx()).unwrap(),
        [2, 2, 2]
    );
    let edge = vec![1.0; 216];
    let e = corner(&d, [6; 3], Some(&edge), &mut ctx()).unwrap_err();
    assert!(e.to_string().contains("leaves the image"));
}
