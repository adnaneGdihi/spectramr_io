//! The mask-centred CropOrPad plan against the owner's float arithmetic, transcribed.

use super::crop_or_pad::{Plan, bounding_box};

type Pairs = Option<[(usize, usize); 3]>;

/// `_compute_mask_center_crop_or_pad`'s loop, in f64 as the owner computes it.
fn owner(
    src: [usize; 3],
    lo: [usize; 3],
    hi: [usize; 3],
    target: Option<[usize; 3]>,
) -> (Pairs, Pairs) {
    let (mut pad, mut crop) = ([(0, 0); 3], [(0, 0); 3]);
    for a in 0..3 {
        let t = target.map_or((hi[a] - lo[a]) as f64, |t| t[a] as f64);
        let mut c = (lo[a] + hi[a]) as f64 / 2.0;
        if (t % 2.0 == 0.0) ^ (c % 1.0 == 0.0) {
            c -= 0.5;
        }
        let (begin, end, s) = (c - t / 2.0, c + t / 2.0, src[a] as f64);
        let (ci, pi) = if begin >= 0.0 {
            (begin, 0.0)
        } else {
            (0.0, -begin)
        };
        let (cf, pf) = if end <= s {
            (s - end, 0.0)
        } else {
            (0.0, end - s)
        };
        pad[a] = (pi as usize, pf as usize);
        crop[a] = (ci as usize, cf as usize);
    }
    let some = |p: [(usize, usize); 3]| (p != [(0, 0); 3]).then_some(p);
    (some(pad), some(crop))
}

#[test]
fn around_box_is_the_owners_placement() {
    let mut n = 0;
    for s in 1..=7 {
        for lo in 0..s {
            for hi in lo + 1..=s {
                for t in (1..=9).map(Some).chain([None]) {
                    let src = [s, s.max(2), 5];
                    let (l, h) = ([lo, 0, 1], [hi, 2, 4]);
                    let target = t.map(|t| [t, t + 1, 3]);
                    let p = Plan::around_box(src, l, h, target);
                    assert_eq!(
                        (p.padding, p.cropping),
                        owner(src, l, h, target),
                        "{s} {lo} {hi} {t:?}"
                    );
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 840);
}

#[test]
fn bounding_box_is_half_open_and_none_when_empty() {
    let shape = [3, 4, 5];
    let mut m = vec![0u8; 60];
    assert_eq!(bounding_box(&m, shape).unwrap(), None);
    m[(4 + 2) * 5 + 3] = 1; // (1, 2, 3)
    m[2 * 4 * 5 + 1] = 7; // (2, 0, 1)
    assert_eq!(
        bounding_box(&m, shape).unwrap(),
        Some(([1, 0, 1], [3, 3, 4]))
    );
    assert!(bounding_box(&m[1..], shape).is_err());
}
