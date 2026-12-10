//! The tiled permute walk against index arithmetic: full reversals (CFL reads), short last axes,
//! odd, rectangular and 1-D shapes, at 1..7 threads.

use super::super::super::core::shape::c_strides;
use super::permute::permute_threads;

const THREADS: [usize; 5] = [1, 2, 3, 4, 7];

fn ramp(n: usize) -> Vec<u64> {
    (0..n as u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect()
}

/// `src.permute(p)` by index arithmetic: the definition the tiled walk must equal.
fn naive_permute(src: &[u64], shape: &[usize], p: &[usize]) -> Vec<u64> {
    let (st, out) = (
        c_strides(shape),
        p.iter().map(|&a| shape[a]).collect::<Vec<_>>(),
    );
    let ost = c_strides(&out);
    let at = |f: usize| {
        (0..p.len())
            .map(|a| ((f / ost[a]) % out[a]) * st[p[a]])
            .sum::<usize>()
    };
    (0..src.len()).map(|f| src[at(f)]).collect()
}

#[test]
fn full_reversals_and_short_last_axes_match_naive() {
    // CFL reads are full reversals; odd, rectangular, 1-D and short-last-axis shapes all cross tiles.
    let cases: [(&[usize], &[usize]); 11] = [
        (&[2, 40, 3, 5], &[3, 2, 1, 0]),
        (&[37, 9, 45], &[2, 1, 0]),
        (&[37], &[0]),
        (&[33, 47], &[1, 0]),
        (&[3, 33, 65], &[2, 1, 0]),
        (&[2, 8, 1, 37, 41], &[4, 3, 2, 1, 0]),
        (&[16, 1, 45, 70], &[3, 2, 1, 0]),
        (&[5, 3, 7, 2, 9], &[4, 3, 2, 1, 0]),
        (&[70, 66, 2], &[2, 0, 1]),
        (&[2, 40, 33], &[0, 2, 1]),
        (&[3, 1, 129, 2], &[1, 3, 0, 2]),
    ];
    for (shape, p) in cases {
        let src = ramp(shape.iter().product());
        let want = naive_permute(&src, shape, p);
        for t in THREADS {
            let mut got = vec![0; src.len()];
            permute_threads(&src, shape, p, &mut got, t).unwrap();
            assert_eq!(got, want, "{shape:?} {p:?} t={t}");
        }
    }
    // Planted: the reversal of an odd cube must not equal its near-miss (2, 0, 1), so a walk that
    // flattened the trailing axes in the wrong order could not pass the cases above.
    let shape = [3usize, 5, 7];
    let src = ramp(105);
    let mut got = vec![0; 105];
    permute_threads(&src, &shape, &[2, 1, 0], &mut got, 1).unwrap();
    assert_ne!(got, naive_permute(&src, &shape, &[2, 0, 1]));
    assert_eq!(got, naive_permute(&src, &shape, &[2, 1, 0]));
}
