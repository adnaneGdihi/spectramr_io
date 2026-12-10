//! `harmonic_basis.rs`: the owner's monomial order and grid, an orthonormal basis, `R^T R = A^T A`
//! with LAPACK's diagonal signs, and the refusals.

use super::*;

/// `x^2 - y^2` and `xy`, two harmonic degree-2 polynomials on the owner's monomial order.
const HARMONIC: [f64; 12] = [1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];

#[test]
fn monomials_are_in_the_owners_order() {
    let d2 = monomial_exponents(2);
    assert_eq!(
        d2,
        vec![
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2]
        ]
    );
    assert_eq!(monomial_exponents(5).len(), 21);
}

#[test]
fn grid_is_symmetric_and_inside_the_ball() {
    let p = ball_points(7, 3.0).unwrap();
    assert!(
        p.iter()
            .all(|q| q[0] * q[0] + q[1] * q[1] + q[2] * q[2] < 9.0)
    );
    assert!(p.contains(&[0.0, 0.0, 0.0]) && p.contains(&[-2.0, 1.0, 0.0]));
    // The axis of n = 7 is -3, -2, ..., 3 exactly, so the ball holds 93 of the 343 points.
    assert_eq!(p.len(), 93);
}

#[test]
fn householder_r_has_lapacks_signs_and_reproduces_the_gram() {
    let (m, n) = (4, 2);
    let a0 = vec![3.0, 1.0, 4.0, -2.0, 0.0, 5.0, 1.0, 1.0];
    let mut a = a0.clone();
    let r = householder_r(&mut a, m, n);
    // dlarfg: beta = -sign(alpha) ||x||, so a positive leading entry gives a negative diagonal.
    assert!(r[0] < 0.0 && r[0] == -(26.0f64).sqrt());
    assert_eq!(r[2], 0.0);
    for i in 0..n {
        for j in 0..n {
            let ata: f64 = (0..m).map(|k| a0[k * n + i] * a0[k * n + j]).sum();
            let rtr: f64 = (0..n).map(|k| r[k * n + i] * r[k * n + j]).sum();
            assert!(
                (ata - rtr).abs() < 1e-12 * ata.abs().max(1.0),
                "{i} {j} {ata} {rtr}"
            );
        }
    }
}

#[test]
fn the_block_is_orthonormal_on_the_ball() {
    let exps = monomial_exponents(2);
    let poly = block_poly(6, 50.0, &exps, &HARMONIC).unwrap();
    let pts = ball_points(6, 50.0).unwrap();
    let g = gradients(&pts, &exps, &poly);
    for i in 0..2 {
        for j in 0..2 {
            let dot: f64 = (0..3 * pts.len())
                .map(|r| g[r * 2 + i] * g[r * 2 + j])
                .sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-13, "{i} {j} {dot}");
        }
    }
}

#[test]
fn the_block_is_independent_of_how_often_it_is_built() {
    let exps = monomial_exponents(3);
    let h: Vec<f64> = (0..7 * 10).map(|i| ((i * 37 % 11) as f64) - 5.0).collect();
    let a = block_poly(5, 40.0, &exps, &h);
    let b = block_poly(5, 40.0, &exps, &h);
    match (a, b) {
        (Ok(a), Ok(b)) => assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        ),
        (Err(Error::Value(a)), Err(Error::Value(b))) => assert_eq!(a, b),
        other => panic!("{other:?}"),
    }
}

fn value_text(r: Result<Vec<f64>>) -> String {
    match r {
        Err(Error::Value(m)) => m,
        other => panic!("{other:?}"),
    }
}

#[test]
fn refusals() {
    let exps = monomial_exponents(2);
    assert_eq!(
        value_text(block_poly(1, 5.0, &exps, &HARMONIC)),
        "n_per_axis must be >= 2 and radius > 0"
    );
    assert_eq!(
        value_text(block_poly(4, 0.0, &exps, &HARMONIC)),
        "n_per_axis must be >= 2 and radius > 0"
    );
    assert_eq!(
        value_text(block_poly(4, 5.0, &exps, &HARMONIC[..7])),
        "harmonic basis: 7 coefficients for 6 monomials"
    );
    assert_eq!(
        value_text(block_poly(usize::MAX / 2, 5.0, &exps, &HARMONIC)),
        format!("ball_points: {} points per axis overflow", usize::MAX / 2)
    );
    let twice = [&HARMONIC[..6], &HARMONIC[..6]].concat();
    assert_eq!(
        value_text(block_poly(4, 5.0, &exps, &twice)),
        "harmonic basis: gradient matrix is rank-deficient at field 1"
    );
    // n = 2 puts every grid point on the sphere's corners, outside the ball: no points at all.
    assert_eq!(
        value_text(block_poly(2, 5.0, &exps, &HARMONIC)),
        "harmonic basis: 0 points cannot span 2 fields"
    );
    let d5 = monomial_exponents(5);
    let text = value_text(block_poly(6, 50.0, &d5, &vec![1.0; d5.len()]));
    assert!(
        text.starts_with("HardwareUnwarp refuses harmonic degree 5 (max 4)"),
        "{text}"
    );
    assert_eq!(stable_degree(&monomial_exponents(4)).unwrap(), 4);
}
