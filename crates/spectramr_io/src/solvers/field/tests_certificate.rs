//! `pdf`'s residual and status recomputed from its output in float64. With `M` the mask, `local =
//! M (phi - D (1 - M) chi)`, so the normal equations' residual is `-(1 - M) D local` and their
//! right-hand side `(1 - M) D M phi`.

use super::*;
use crate::solvers::field::kernels::dipole;
use crate::solvers::methods::{STATS, Stat};
use crate::solvers::space::status;

const D: Dims = [4, 8, 8];

/// `|(1 - M) D x|` with the dipole convolution as a direct sum.
fn outside(x: &[f64], mask: &[f32]) -> f64 {
    let n = x.len();
    let at = |v: usize| [v / (D[1] * D[2]), v / D[2] % D[1], v % D[2]];
    let k = dipole(D, [1.0; 3], [1.0, 0.0, 0.0], 1).unwrap();
    let phase = |a: [usize; 3], b: [usize; 3]| -> f64 {
        (0..3)
            .map(|i| 2.0 * PI * a[i] as f64 * b[i] as f64 / D[i] as f64)
            .sum()
    };
    let image: Vec<f64> = (0..n)
        .map(|r| {
            (0..n)
                .map(|q| k[q] * phase(at(q), at(r)).cos())
                .sum::<f64>()
                / n as f64
        })
        .collect();
    let shift = |r: usize, q: usize| {
        let (r, q) = (at(r), at(q));
        let o = [0, 1, 2].map(|i| (r[i] + D[i] - q[i]) % D[i]);
        (o[0] * D[1] + o[1]) * D[2] + o[2]
    };
    (0..n)
        .filter(|&r| mask[r] == 0.0)
        .map(|r| {
            (0..n)
                .map(|q| image[shift(r, q)] * x[q])
                .sum::<f64>()
                .powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn pdf_reports_the_residual_of_what_it_returns() {
    let n: usize = D.iter().product();
    let mask: Vec<f32> = (0..n)
        .map(|v| f32::from(u8::from((2..6).contains(&(v % D[2])))))
        .collect();
    let field: Vec<C32> = draw(5, n).iter().map(|v| C32::new(v.re, 0.0)).collect();
    let phi: Vec<f64> = field
        .iter()
        .zip(&mask)
        .map(|(f, m)| f64::from(f.re * m))
        .collect();
    let s = shape(1, D, vec![Input::Mask], true);
    // Converged, stopped where the recurrence has drifted, and stopped at once.
    for (tol, max_iter) in [(0.05, 100), (1e-3, 30), (1e-3, 1)] {
        let mut o: Vec<_> = ["voxel_z", "voxel_y", "voxel_x"]
            .map(|v| (v, Meta::Float(1.0)))
            .to_vec();
        o.push(("tol", Meta::Float(tol)));
        o.push(("max_iter", Meta::Int(max_iter)));
        let (out, r) = run_one("pdf", &s, &field, Some(&mask), &o).unwrap();
        let at = |k: Stat| r[k as usize * r.len() / STATS.len()];
        let local: Vec<f64> = out[0].iter().map(|v| f64::from(v.re)).collect();
        let truth = outside(&local, &mask) / outside(&phi, &mask);
        let (got, residual) = (at(Stat::Status), at(Stat::Residual));
        println!("pdf: status {got}, reported {residual:.3e}, outside {truth:.3e}");
        assert!((residual - truth).abs() <= 1e-3 * truth + 1e-6);
        if max_iter < 100 {
            assert_eq!(got, status::MAX_ITER);
            assert!(truth > tol);
        } else {
            assert_eq!(got, status::CONVERGED);
            assert!(truth <= 1.3 * tol);
        }
    }
}
