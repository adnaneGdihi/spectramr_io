//! The gather's folded path (a one-index innermost map) against index arithmetic: depth-1 patches,
//! with crops, flips, pads and fills on the axes above, odd shapes, trailing singleton axes and
//! every element size, at several thread counts. A planted near miss shows the definition sees an
//! off-by-one fold.

use super::gather::{FILL, gather_threads};

/// Every output element through the maps by index arithmetic.
fn naive<T: Copy>(src: &[T], shape: &[usize], maps: &[Vec<isize>], fill: T) -> Vec<T> {
    let out: Vec<usize> = maps.iter().map(Vec::len).collect();
    let n: usize = out.iter().product();
    let mut dst = Vec::with_capacity(n);
    for lin in 0..n {
        let (mut rest, mut off, mut hit) = (lin, 0usize, true);
        let mut stride_src = 1usize;
        let mut idx = vec![0; out.len()];
        for a in (0..out.len()).rev() {
            idx[a] = rest % out[a];
            rest /= out[a];
        }
        for a in (0..out.len()).rev() {
            let v = maps[a][idx[a]];
            if v == FILL {
                hit = false;
            } else {
                off += v as usize * stride_src;
            }
            stride_src *= shape[a];
        }
        dst.push(if hit { src[off] } else { fill });
    }
    dst
}

fn crop(from: usize, len: usize) -> Vec<isize> {
    (from..from + len).map(|i| i as isize).collect()
}

/// `(source shape, maps)`: the last non-singleton axis always picks one index.
fn cases() -> Vec<(Vec<usize>, Vec<Vec<isize>>)> {
    let flip = |n: usize| (0..n).rev().map(|i| i as isize).collect::<Vec<_>>();
    let pad = |n: usize| {
        let mut m = vec![FILL; 2];
        m.extend((0..n).map(|i| i as isize));
        m.push(FILL);
        m
    };
    vec![
        // fastMRI-like (C, H, W, D) cut to (C, h, w, 1).
        (
            vec![2, 37, 23, 9],
            vec![crop(0, 2), crop(5, 20), crop(3, 17), vec![4]],
        ),
        // The whole H and W (identity above the fold), as an M4Raw patch.
        (
            vec![3, 16, 12, 18],
            vec![crop(0, 3), crop(0, 16), crop(0, 12), vec![17]],
        ),
        // A flipped row axis and a padded lead axis.
        (
            vec![2, 11, 13, 5],
            vec![crop(0, 2), pad(11), flip(13), vec![0]],
        ),
        // A FILL inside the row axis and a lead-axis FILL row.
        (
            vec![1, 6, 7, 3],
            vec![vec![0, FILL], crop(1, 4), vec![2, FILL, 0, 6], vec![1]],
        ),
        // Trailing singleton axes after the fold, and a 2-D source.
        (
            vec![4, 9, 1, 1],
            vec![crop(1, 3), vec![8], vec![0], vec![0]],
        ),
        (vec![31, 5], vec![crop(2, 29), vec![3]]),
    ]
}

fn check<T: Copy + PartialEq + std::fmt::Debug + Send + Sync>(mk: impl Fn(usize) -> T, fill: T) {
    for (shape, maps) in cases() {
        let n: usize = shape.iter().product();
        let src: Vec<T> = (0..n).map(&mk).collect();
        let want = naive(&src, &shape, &maps, fill);
        for t in [1, 2, 3, 7] {
            let mut got = vec![fill; want.len()];
            gather_threads(&src, &shape, &maps, fill, &mut got, t).unwrap();
            assert_eq!(got, want, "{shape:?} {maps:?} t={t}");
        }
    }
}

#[test]
fn a_depth_one_patch_matches_index_arithmetic_for_every_element_size() {
    check(|i| i as u8, 0xEE);
    check(|i| i as u16, 0xEEEE);
    check(|i| i as f32 * 0.5 + 1.0, -7.0);
    check(|i| i as f64 - 3.25, f64::MAX);
    check(|i| [i as u64, !(i as u64)], [9, 9]);
}

#[test]
fn a_large_patch_is_the_same_on_any_thread_count() {
    let shape = [2, 160, 96, 12];
    let maps = vec![crop(0, 2), crop(0, 160), crop(8, 80), vec![7]];
    let src: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|i| i as f32)
        .collect();
    let want = naive(&src, &shape, &maps, 0.0);
    for t in [1, 4, 8] {
        let mut got = vec![0.0; want.len()];
        gather_threads(&src, &shape, &maps, 0.0, &mut got, t).unwrap();
        assert_eq!(got, want, "t={t}");
    }
}

/// A planted near miss: the fold read one index off (`c + 1`) differs from the definition.
#[test]
fn the_definition_sees_an_off_by_one_fold() {
    let (shape, maps) = cases().swap_remove(0);
    let src: Vec<u32> = (0..shape.iter().product::<usize>() as u32).collect();
    let want = naive(&src, &shape, &maps, 0);
    let mut off = maps.clone();
    off[3] = vec![off[3][0] + 1];
    assert_ne!(naive(&src, &shape, &off, 0), want);
}
