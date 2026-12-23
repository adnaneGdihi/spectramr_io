//! The certificate of `sms_sense` (`../tests_certificate.rs`) on two slices, one of them shifted: the
//! dense `A` is the SENSE matrix of the two map sets times the CAIPI phase from its definition.

use crate::core::meta::Meta;
use crate::solvers::check::{hard, solver};
use crate::solvers::meta::Input;
use crate::solvers::run_cpu::{Data, solve};
use crate::solvers::space::C32;
use crate::solvers::tests::certificate::judge;
use crate::solvers::tests::{C64, Problem, draw, wide};

const N: usize = 16;

/// The record and the images at the shift `d` of the second slice along `axis`.
fn certify(axis: &str, d: f32, hostile: bool) {
    let what = format!("sms_sense {axis} {d} (hostile: {hostile})");
    let p = Problem::new((1, 6, 2), (N, N));
    let shifts = [0.0, d];
    let mut shape = p.shape();
    shape.arrays = vec![("shifts".into(), vec![2])];
    let mut a = p.slices();
    a.arrays = vec![Data::Real(&shifts)];
    let start: Vec<C32> = draw(77, 2 * N * N).iter().map(|z| z * 1e4).collect();
    let mut given = vec![("pe_axis".to_string(), Meta::Str(axis.into()))];
    if hostile {
        given.extend(["max_iter", "check_every"].map(|k| (k.to_string(), Meta::Int(1))));
        shape.inputs.push(Input::InitialImage);
        a.x_init = Some(&start);
    }
    let m = solver("sms_sense").unwrap();
    let host = vec![("shifts".to_string(), shifts.to_vec())];
    let q = hard(m, &shape, &given).unwrap().with_host(host);
    let mut x = vec![C32::default(); 2 * N * N];
    let r = solve(m.name, &shape, &q, &a, vec![&mut x], 1).unwrap();

    let mut dense = p.dense();
    for (e, row) in dense.iter_mut().enumerate() {
        let k = e % (N * N);
        let at = if axis == "w" { k % N } else { k / N };
        let turn = f64::from(d) * (at as f64 - (N / 2) as f64);
        let phase = C64::from_polar(1.0, -std::f64::consts::TAU * turn);
        row[N * N..].iter_mut().for_each(|v| *v *= phase);
    }
    let y: Vec<C64> = (p.y.iter().enumerate())
        .map(|(k, y)| wide(y) * f64::from(p.mask[k % p.mask.len()]))
        .collect();
    let tol = q.number("tol").unwrap();
    judge(m, &what, (&dense, &y), (&x, &r), (tol, 0.0), hostile);
}

#[test]
fn the_reported_residual_and_status_hold_outside_the_solver() {
    // 0.25 of 16 samples is folded into the map sets, 0.3 is not.
    for axis in ["w", "h"] {
        for d in [0.25, 0.3, -0.3] {
            certify(axis, d, false);
            certify(axis, d, true);
        }
    }
}
