use super::*;

fn diag(d: [f64; 3], t: [f64; 3]) -> Affine {
    let mut a = [[0.0; 4]; 4];
    for k in 0..3 {
        a[k][k] = d[k];
        a[k][3] = t[k];
    }
    a[3][3] = 1.0;
    a
}

fn codes(a: &Affine) -> String {
    axcodes(a).unwrap().iter().collect()
}

#[test]
fn axis_codes_follow_the_signs_and_the_permutation() {
    assert_eq!(codes(&diag([1.0, 1.0, 1.0], [0.0; 3])), "RAS");
    assert_eq!(codes(&diag([-2.0, -2.0, 3.0], [0.0; 3])), "LPS");
    let mut p = [[0.0; 4]; 4];
    // index axis 0 -> S, 1 -> L, 2 -> A
    p[2][0] = 1.5;
    p[0][1] = -1.0;
    p[1][2] = 2.0;
    p[3][3] = 1.0;
    assert_eq!(codes(&p), "SLA");
}

#[test]
fn an_oblique_affine_takes_its_dominant_axes() {
    let a: Affine = [
        [0.0, -1.2, 0.3, 10.0],
        [0.9, 0.0, 0.1, -20.5],
        [0.2, 0.1, 2.5, 7.25],
        [0.0, 0.0, 0.0, 1.0],
    ];
    assert_eq!(codes(&a), "ALS");
}

#[test]
fn a_rank_deficient_or_non_finite_affine_raises() {
    let flat = diag([1.0, 1.0, 0.0], [0.0; 3]);
    assert!(matches!(axcodes(&flat), Err(Error::Value(_))));
    let mut nan = diag([1.0; 3], [0.0; 3]);
    nan[0][1] = f64::NAN;
    assert!(matches!(axcodes(&nan), Err(Error::Value(m)) if m.contains("non-finite")));
}

#[test]
fn canonical_of_ras_is_a_no_op_and_lps_flips_two_axes() {
    assert!(
        canonical(&diag([1.0, 2.0, 3.0], [1.0; 3]), [4, 5, 6])
            .unwrap()
            .is_none()
    );
    let c = canonical(&diag([-1.0, -1.0, 1.0], [0.0; 3]), [4, 5, 6])
        .unwrap()
        .unwrap();
    assert_eq!(c.flips, [true, true, false]);
    assert_eq!(c.perm, [0, 1, 2]);
    // voxel (0, 0, 0) of the flipped array is the old (3, 4, 0), at x = -3, y = -4.
    assert_eq!(c.affine, diag([1.0, 1.0, 1.0], [-3.0, -4.0, 0.0]));
}

#[test]
fn canonical_of_a_permutation_swaps_the_array_axes() {
    let mut p = [[0.0; 4]; 4];
    p[1][0] = 1.0;
    p[0][1] = 1.0;
    p[2][2] = 1.0;
    p[3][3] = 1.0;
    let c = canonical(&p, [4, 5, 6]).unwrap().unwrap();
    assert_eq!(c.flips, [false; 3]);
    assert_eq!(c.perm, [1, 0, 2]);
    assert_eq!(c.affine, diag([1.0; 3], [0.0; 3]));
}

#[test]
fn apply_ignores_the_bottom_row() {
    let aff = [
        2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 4.0, 0.5, 9.0, 9.0, 9.0, 9.0,
    ];
    let mut out = [0.0; 3];
    apply(&aff, 4, 4, &[1.0, 2.0, 3.0], &mut out);
    assert_eq!(out, [3.0, 5.0, 12.5]);
}

// The affines below are those of `tests/goldens/gen_orientation_golden.py`; the comments name
// nibabel's answer where it differs from core's.

fn rzs(m: [[f64; 3]; 3]) -> Affine {
    let mut a = [[0.0; 4]; 4];
    for i in 0..3 {
        a[i][..3].copy_from_slice(&m[i]);
        a[i][3] = (i + 1) as f64;
    }
    a[3][3] = 1.0;
    a
}

#[test]
fn pinned_contested_axis_affine() {
    // nibabel: RAS.
    let a = rzs([[0.3, 0.0, 0.0], [0.954, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert_eq!(codes(&a), "RAS");
}

#[test]
fn pinned_axis_assignment_order_on_a_conflicted_oblique() {
    // nibabel assigns the strongest input axis first and gets "ALS"; core goes in input order.
    let a = rzs([
        [0.311373481, -0.941817467, -0.126595474],
        [0.666366859, 0.311373481, -0.677496689],
        [0.677496689, 0.126595474, 0.724549393],
    ]);
    assert_eq!(codes(&a), "SLP");
}

#[test]
fn pinned_agreement_with_nibabel_on_rotation_flip_and_identity() {
    let (c, s) = (0.866_025_403_784_438_6, 0.5);
    let r30 = rzs([
        [1.5 * c, -2.0 * s, 0.0],
        [1.5 * s, 2.0 * c, 0.0],
        [0.0, 0.0, 2.5],
    ]);
    assert_eq!(codes(&r30), "RAS");
    assert_eq!(codes(&diag([-1.0, 1.0, -2.0], [1.0, 2.0, 3.0])), "LAI");
    assert_eq!(codes(&diag([1.0; 3], [0.0; 3])), "RAS");
}

#[test]
fn pinned_near_singular_full_rank_raises() {
    // columns 0 and 1 differ by 1e-9, a ~7e-10 singular value: nibabel labels it "RAS".
    let a = rzs([[1.0, 1.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 1.0]]);
    assert!(matches!(axcodes(&a), Err(Error::Value(m)) if m.contains("rank deficient")));
}

#[test]
fn pinned_flat_affine_raises_where_nibabel_drops_the_axis() {
    // nibabel: ('R', 'A', None).
    let a = diag([1.0, 1.0, 0.0], [1.0, 2.0, 3.0]);
    assert!(matches!(axcodes(&a), Err(Error::Value(m)) if m.contains("rank deficient")));
}
