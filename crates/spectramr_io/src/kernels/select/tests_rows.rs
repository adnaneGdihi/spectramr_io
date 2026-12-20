//! The row-batched selections against the flat kernels and the documented tie rule.

use super::rows::{argsort_rows_into, kth_rows_into, topk_rows_into};
use super::*;

#[test]
fn topk_rows_equal_the_flat_kernel_per_row_and_order_ties_by_index() {
    let x: [f32; 12] = [
        1.0,
        3.0,
        3.0,
        f32::NAN,
        0.0,
        -0.0,
        2.0,
        2.0,
        2.0,
        1.0,
        5.0,
        5.0,
    ];
    for largest in [true, false] {
        let (mut v, mut i) = ([0f32; 9], [0i64; 9]);
        topk_rows_into(&x, 3, largest, &mut v, &mut i).unwrap();
        for r in 0..3 {
            let row = &x[r * 4..r * 4 + 4];
            let (mut fv, mut fi, mut s) = ([0f32; 3], [0i64; 3], [0usize; 4]);
            topk_into(row, 3, largest, &mut fv, &mut fi, &mut s).unwrap();
            assert_eq!(&i[r * 3..r * 3 + 3], &fi[..]);
            let bits = |a: &[f32]| a.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&v[r * 3..r * 3 + 3]), bits(&fv));
        }
    }
    let (mut v, mut i) = ([0f32; 6], [0i64; 6]);
    topk_rows_into(&x, 3, true, &mut v, &mut i).unwrap();
    // Row 0: NaN is the largest, then the tied 3.0s in index order.
    assert_eq!(&i[0..2], &[3, 1]);
    // Row 1: the three tied 2.0s, lower index first.
    assert_eq!(&i[2..4], &[2, 3]);
    // Row 2: 5.0 at 2 then 3.
    assert_eq!(&i[4..6], &[2, 3]);
}

#[test]
fn argsort_rows_is_stable_both_ways_with_nan_at_the_large_end() {
    let x: [f32; 10] = [0.0, -0.0, f32::NAN, -1.0, 0.0, 2.0, 2.0, f32::NAN, 1.0, 2.0];
    let mut o = [0i64; 10];
    argsort_rows_into(&x, 2, false, &mut o).unwrap();
    assert_eq!(&o[..5], &[3, 0, 1, 4, 2]);
    assert_eq!(&o[5..], &[3, 0, 1, 4, 2]);
    argsort_rows_into(&x, 2, true, &mut o).unwrap();
    assert_eq!(&o[..5], &[2, 0, 1, 4, 3]);
    assert_eq!(&o[5..], &[2, 0, 1, 4, 3]);
}

#[test]
fn kth_rows_equal_the_flat_kernel_and_refuse_bad_shapes() {
    let x: [i32; 8] = [4, 1, 1, 9, 7, 7, 7, 0];
    let mut out = [0i32; 2];
    kth_rows_into(&x, 1, &mut out).unwrap();
    assert_eq!(out, [1, 7]);
    assert!(kth_rows_into(&x, 4, &mut out).is_err());
    assert!(kth_rows_into(&x, 0, &mut [0i32; 3]).is_err());
    assert!(topk_rows_into(&x, 0, true, &mut [], &mut []).is_err());
    assert!(argsort_rows_into(&x, 3, false, &mut [0i64; 8]).is_err());
}
