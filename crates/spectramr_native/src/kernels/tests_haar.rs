//! `haar.rs` against `recon_cs.haar_transform` on every row of `tests/goldens/haar_golden.tsv`
//! (`gen_haar_golden.py`): forward and inverse, real and complex, bitwise.

use super::haar;
use num_complex::Complex;

const GOLDEN: &str = include_str!("../../../../tests/goldens/haar_golden.tsv");

fn floats(block: &str) -> Vec<f32> {
    block
        .split(' ')
        .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap()))
        .collect()
}

fn pairs(v: &[f32]) -> Vec<Complex<f32>> {
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex::new(p[0], p[1]))
        .collect()
}

fn same<T: PartialEq + std::fmt::Debug>(got: &[T], want: &[T], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g, w, "{what}: element {i}");
    }
}

#[test]
fn every_golden_plane_matches_the_owner_bitwise() {
    let mut rows = 0;
    for line in GOLDEN.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [h, w, levels] = [1, 2, 3].map(|i| f[i].parse::<usize>().unwrap());
        let [x, fwd, inv] = [4, 5, 6].map(|i| floats(f[i]));
        let what = format!("{} {h}x{w} L{levels}", f[0]);
        if f[0] == "complex" {
            let (mut a, fwd, inv) = (pairs(&x), pairs(&fwd), pairs(&inv));
            haar::plane(&mut a, h, w, levels, false);
            same(&a, &fwd, &what);
            haar::plane(&mut a, h, w, levels, true);
            same(&a, &inv, &what);
        } else {
            let mut a = x;
            haar::plane(&mut a, h, w, levels, false);
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                fwd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{what}"
            );
            haar::plane(&mut a, h, w, levels, true);
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                inv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{what}"
            );
        }
        rows += 1;
    }
    assert_eq!(rows, 14);
}

#[test]
fn zero_levels_leave_the_plane_and_one_level_is_orthonormal() {
    let mut a = vec![1.0f32, 2.0, 3.0, 4.0];
    haar::plane(&mut a, 2, 2, 0, false);
    assert_eq!(a, [1.0, 2.0, 3.0, 4.0]);
    haar::plane(&mut a, 2, 2, 1, false);
    let energy: f32 = a.iter().map(|v| v * v).sum();
    assert!((energy - 30.0).abs() < 1e-4, "{energy}");
    assert!((a[0] - 5.0).abs() < 1e-5, "{a:?}");
}
