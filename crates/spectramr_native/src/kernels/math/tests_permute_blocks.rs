//! The blocked transpose (`permute_blocks::walk_block`) against index arithmetic: M4Raw's
//! `reps_stacked` permute and its neighbours (short `q` of 1..3 elements, a pre axis, extra middle
//! axes, partial last blocks, odd sizes), through the copy, byte and mapped entries, at 1..7
//! threads, with planted near misses the comparison must see.

use super::super::super::core::shape::c_strides;
use super::permute::{permute_bytes, permute_map_threads, permute_threads};
use super::permute_blocks::blocks;

const THREADS: [usize; 4] = [1, 2, 3, 7];

fn ramp(n: usize) -> Vec<u64> {
    (0..n as u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect()
}

/// `src.permute(p)` element by element: output index `f` reads source index `at(f)`.
fn naive<T: Copy>(src: &[T], shape: &[usize], p: &[usize]) -> Vec<T> {
    let st = c_strides(shape);
    let out: Vec<usize> = p.iter().map(|&a| shape[a]).collect();
    let ost = c_strides(&out);
    let at = |f: usize| -> usize {
        (0..p.len())
            .map(|a| ((f / ost[a]) % out[a]) * st[p[a]])
            .sum()
    };
    (0..src.len()).map(|f| src[at(f)]).collect()
}

/// Shapes in the block class: `(S, C, H, W, q)` to `(C, q, H, W, S)` and variants.
const CASES: [(&[usize], &[usize]); 10] = [
    (&[18, 4, 16, 16, 2], &[1, 4, 2, 3, 0]),
    (&[3, 2, 17, 31, 2], &[1, 4, 2, 3, 0]),
    (&[18, 1, 40, 60, 2], &[1, 4, 2, 3, 0]),
    (&[5, 3, 7, 9, 3], &[1, 4, 2, 3, 0]),
    (&[7, 2, 3, 5, 2], &[4, 1, 2, 3, 0]),
    (&[2, 3, 4, 5, 6, 2], &[1, 5, 2, 3, 4, 0]),
    (&[33, 600, 2], &[2, 1, 0]),
    (&[2, 9, 1000, 2], &[1, 3, 2, 0]),
    (&[4, 300, 1], &[2, 1, 0]),
    (&[18, 4, 256, 2], &[1, 3, 2, 0]),
];

#[test]
fn blocked_shapes_match_index_arithmetic_through_every_entry() {
    for (shape, p) in CASES {
        let src = ramp(shape.iter().product());
        let want = naive(&src, shape, p);
        for t in THREADS {
            let mut got = vec![0u64; src.len()];
            permute_threads(&src, shape, p, &mut got, t).unwrap();
            assert_eq!(got, want, "{shape:?} {p:?} t={t}");
        }
        // f32 through the byte entry, and a cast through the mapped entry.
        let f: Vec<f32> = src.iter().map(|&v| (v >> 40) as f32).collect();
        let want_f = naive(&f, shape, p);
        let mut got_b = vec![0u8; 4 * f.len()];
        let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_ne_bytes()).collect();
        permute_bytes(&bytes, 4, shape, p, &mut got_b, 3).unwrap();
        let got_f: Vec<f32> = got_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_ne_bytes(b))
            .collect();
        assert_eq!(got_f, want_f, "bytes {shape:?}");
        let mut got_d = vec![0f64; f.len()];
        permute_map_threads(&f, shape, p, &mut got_d, f64::from, 2).unwrap();
        let want_d: Vec<f64> = want_f.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(got_d, want_d, "mapped {shape:?}");
    }
}

#[test]
fn the_production_shape_takes_the_block_path() {
    // `(18, 4, 256, 256, 2)` by `[1, 4, 2, 3, 0]` merges H and W: output axes (extent, source stride)
    // are C, q, H*W, S. The predicate must claim it, and must leave a long `q` to the TILE walk.
    let axes = [(4, 131_072), (2, 1), (65_536, 2), (18, 524_288)];
    assert!(blocks(&axes, 1));
    assert!(
        !blocks(&[(4, 131_072), (64, 1), (65_536, 64), (18, 524_288)], 1),
        "long q"
    );
    assert!(
        !blocks(&[(2, 1), (18, 524_288)], 0),
        "no axis above the innermost"
    );
    assert!(
        !blocks(&[(2, 1), (65_536, 3), (18, 524_288)], 0),
        "run broken along r"
    );
}

#[test]
fn planted_near_misses_differ_from_the_definition() {
    let (shape, p) = CASES[1];
    let src = ramp(shape.iter().product());
    let want = naive(&src, shape, p);
    let mut got = vec![0u64; src.len()];
    permute_threads(&src, shape, p, &mut got, 1).unwrap();
    assert_eq!(got, want);
    // H and W exchanged in the permutation, and the two q planes exchanged, are different outputs.
    let mut swapped = vec![0u64; src.len()];
    permute_threads(&src, shape, &[1, 4, 3, 2, 0], &mut swapped, 1).unwrap();
    assert_ne!(swapped, want, "H and W exchanged");
    let half = want.len() / 2;
    let (a, b) = want.split_at(half);
    let rolled: Vec<u64> = b.iter().chain(a).copied().collect();
    assert_ne!(rolled, want, "q planes exchanged");
    // One output row shifted by one innermost index.
    let mut shifted = want.clone();
    shifted[..18].rotate_left(1);
    assert_ne!(shifted, want, "row shifted");
}
