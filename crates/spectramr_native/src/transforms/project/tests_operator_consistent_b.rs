//! `operator_consistent.rs`: the whole re-simulation against a naive float64 centred DFT, the
//! maps and the record (helpers in `tests_operator_consistent`).

use super::super::super::kernels::linalg::C64;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::operator_consistent::Given;
use super::operator_sim::{Element, Group};
use super::tests_operator_consistent::{normals, stage, subject};
use num_complex::Complex;

/// `n^-1/2 sum_j x[j] exp(sign 2 pi i (k - h)(j - h) / n)` over both axes of a `(p, r)` plane.
pub(super) fn dft2(x: &[C64], p: usize, r: usize, sign: f64) -> Vec<C64> {
    let tw = |n: usize, k: usize, j: usize| {
        let h = (n / 2) as f64;
        C64::from_polar(
            1.0,
            sign * std::f64::consts::TAU * (k as f64 - h) * (j as f64 - h) / n as f64,
        )
    };
    let mut out = vec![C64::new(0.0, 0.0); p * r];
    for (q, o) in out.iter_mut().enumerate() {
        for (j, v) in x.iter().enumerate() {
            *o += v * tw(p, q / r, j / r) * tw(r, q % r, j % r);
        }
        *o /= ((p * r) as f64).sqrt();
    }
    out
}

#[test]
fn resimulation_matches_a_float64_reference() {
    let [c, w, h, d] = [2, 5, 3, 2];
    let (p, r) = (w, h);
    let mut s = subject([c, w, h, d]);
    let get = |s: &Subject<'_>, k: &str| s.image(k).unwrap().data().clone().into_owned();
    let (k0, m0) = (get(&s, "kspace"), get(&s, "sensitivity_complex"));
    let wn = normals(2 * d * p * r * c, 4);
    let w_owner: Vec<C64> = wn
        .as_chunks::<2>()
        .0
        .iter()
        .map(|q| C64::new(f64::from(q[0]), f64::from(q[1])))
        .collect();
    let given = Given {
        element: Element {
            group: Group::FlipPe,
            shift: (0, 0),
        },
        noise: vec![("kspace".into(), w_owner.clone())],
    };
    let st = stage(vec![Group::FlipPe], c, Some(given));
    st.apply(&mut s, &mut ctx(false, 1)).unwrap();
    // Canonical (D, C, PE=W, RO=H) reads of the TorchIO inputs.
    let kv = k0.view::<f32>().unwrap();
    let mv = m0.view::<Complex<f32>>().unwrap();
    let tio = |ch: usize, pp: usize, rr: usize, dd: usize| ((ch * w + pp) * h + rr) * d + dd;
    let mut ymax = 0f64;
    let mut want = vec![C64::new(0.0, 0.0); 2 * c * w * h * d];
    for dd in 0..d {
        let ksl = |ch: usize| -> Vec<C64> {
            (0..p * r)
                .map(|q| {
                    C64::new(
                        f64::from(kv[tio(2 * ch, q / r, q % r, dd)]),
                        f64::from(kv[tio(2 * ch + 1, q / r, q % r, dd)]),
                    )
                })
                .collect()
        };
        let msl = |ch: usize| -> Vec<C64> {
            (0..p * r)
                .map(|q| {
                    let z = mv[tio(ch, q / r, q % r, dd)];
                    C64::new(f64::from(z.re), f64::from(z.im))
                })
                .collect()
        };
        let imgs: Vec<Vec<C64>> = (0..c).map(|ch| dft2(&ksl(ch), p, r, 1.0)).collect();
        let den: Vec<f64> = (0..p * r)
            .map(|q| (0..c).map(|ch| msl(ch)[q].norm_sqr()).sum())
            .collect();
        let floor = 1e-2 * den.iter().cloned().fold(f64::MIN, f64::max);
        let x: Vec<C64> = (0..p * r)
            .map(|q| {
                (0..c)
                    .map(|ch| imgs[ch][q] * msl(ch)[q].conj())
                    .sum::<C64>()
                    / den[q].max(floor)
            })
            .collect();
        let flip = |v: &[C64]| -> Vec<C64> {
            (0..p * r).map(|q| v[(p - 1 - q / r) * r + q % r]).collect()
        };
        let xf = flip(&x);
        let mask: Vec<f64> = (0..p * r)
            .map(|q| {
                if (0..c).any(|ch| crate::kernels::math::exact::cabs(ksl(ch)[q]) > 0.0) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        for ch in 0..c {
            let sf = flip(&msl(ch));
            let prod: Vec<C64> = (0..p * r).map(|q| xf[q] * sf[q]).collect();
            let y = dft2(&prod, p, r, -1.0);
            for q in 0..p * r {
                let wq = |cc: usize| w_owner[((dd * p + q / r) * r + q % r) * c + cc];
                let z: C64 = (0..c).map(|cc| st.0.chol[ch * c + cc] * wq(cc)).sum();
                let v = y[q] * mask[q] + z * 0.5 * mask[q];
                ymax = ymax.max(crate::kernels::math::exact::cabs(v));
                want[tio(2 * ch, q / r, q % r, dd)] = C64::new(v.re, 0.0);
                want[tio(2 * ch + 1, q / r, q % r, dd)] = C64::new(v.im, 0.0);
            }
        }
    }
    let got = s
        .image("kspace")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    let err = got
        .iter()
        .zip(&want)
        .map(|(&g, w)| (f64::from(g) - w.re).abs())
        .fold(0.0, f64::max);
    assert!(err <= 1e-6 * ymax, "max error {err} of peak {ymax}");
    let maps = s
        .image("sensitivity_complex")
        .unwrap()
        .data()
        .view::<Complex<f32>>()
        .unwrap()
        .to_vec();
    for (i, &got) in maps.iter().enumerate() {
        let (ch, ww, rest) = (i / (w * h * d), (i / (h * d)) % w, i % (h * d));
        assert_eq!(got, mv[(ch * w + (w - 1 - ww)) * h * d + rest]);
    }
    let mag = s
        .image("sensitivity")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    assert!(
        mag.iter()
            .zip(&maps)
            .all(|(&a, z)| (a - crate::kernels::math::exact::cabs(*z)).abs()
                <= 1e-6 * crate::kernels::math::exact::cabs(*z))
    );
    match s.get("operator_consistent_augmentation_record") {
        Some(Entry::Meta(Meta::Str(v))) => assert_eq!(v, "group=flip_pe;shift=(0, 0);sigma=1.5"),
        other => panic!("{other:?}"),
    }
}
