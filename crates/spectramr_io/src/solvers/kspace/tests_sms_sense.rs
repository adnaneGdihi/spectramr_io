//! The certificate of `sms_sense` (`../tests_certificate.rs`) on two slices, one of them shifted: the
//! dense `A` is the SENSE matrix of the two map sets times the CAIPI phase from its definition.

use super::sms::Sms;
use super::sms_op::SmsSense;
use crate::core::meta::Meta;
use crate::solvers::check::{hard, solver};
use crate::solvers::meta::Input;
use crate::solvers::ops::Operator;
use crate::solvers::run_cpu::{Data, solve};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::solvers::tests::certificate::judge;
use crate::solvers::tests::{C64, Problem, draw, off, wide};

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

/// `A^H A x` and `A^H (A x)` of the items of `p`, whose masks are its own.
fn normals(p: &Problem, x: &[C32], along_w: bool, threads: usize) -> (Vec<C32>, Vec<C32>) {
    let s = CpuSpace::new(p.c.grid.items, threads);
    let shifts = [0.0, 0.3, -0.45];
    let m = Sms {
        slices: p.c.sets,
        coils: p.c.coils,
        along_w,
    };
    let maps = CpuVector::In(&p.maps);
    let mask = (CpuWeights::In(&p.mask), p.lead);
    let top = s.scalars(1.0).unwrap();
    let own = CpuWeights::In(&shifts);
    let mut a = SmsSense::new(&s, (p.c, m), maps, (&own, &shifts), mask, top).unwrap();
    let mut y = s.vector(a.data_len()).unwrap();
    let (mut one, mut two) = (
        s.vector(a.image_len()).unwrap(),
        s.vector(a.image_len()).unwrap(),
    );
    a.normal(&s, &CpuVector::In(x), &mut one).unwrap();
    a.forward(&s, &CpuVector::In(x), &mut y).unwrap();
    a.adjoint(&s, &y, &mut two).unwrap();
    (one.get().to_vec(), two.get().to_vec())
}

#[test]
fn the_normal_operator_is_the_adjoint_of_the_forward_one_whatever_the_masks_of_a_batch() {
    for (h, w) in [(16, 20), (15, 9)] {
        let mut p = Problem::new((4, 3, 3), (h, w));
        let v: Vec<f32> = draw(9, h * w).iter().map(|z| z.re.abs()).collect();
        // Alike along rows, along columns, along neither and along both.
        let kinds = |e: usize| [v[e % w], v[e / w], v[e], 0.7];
        p.mask = (0..4 * h * w)
            .map(|e| kinds(e % (h * w))[e / (h * w)])
            .collect();
        p.lead.items = 4;
        let x = draw(8, 4 * p.c.image());
        for along_w in [true, false] {
            let (one, two) = normals(&p, &x, along_w, 3);
            for i in 0..4 {
                let (n, hw) = (p.c.image(), h * w);
                let at = i * n..(i + 1) * n;
                let err = off(&one[at.clone()], &two[at.clone()]);
                assert!(err < 1e-6, "{h} {w} {along_w} {i}: {err:e}");
                let mut own = p.item(i);
                own.mask = p.mask[i * hw..(i + 1) * hw].to_vec();
                own.lead.items = 1;
                let alone = normals(&own, &x[at.clone()], along_w, 1).0;
                assert!(
                    alone == one[at],
                    "{h} {w} {along_w} {i}: its batch changes it"
                );
            }
        }
    }
}
