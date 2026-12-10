//! `qmap_ulf.rs`: both renders against a float64 reference (Ernst, naive centred DFT, the given
//! noise and tones), thread bytes, the draw scope, the refusals.

use super::super::super::core::error::Error;
use super::super::super::kernels::linalg::C64;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::super::sample::{Domain, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::qmap_ulf::QmapUlf;
use super::qmap_ulf_draws::UlfDraws;
use super::tests_joint_rotation::{subject, values};
use super::tests_operator_consistent_b::dft2;
use super::tests_replaying::{Replaying, array};

const EMI: [(f64, f64); 3] = [(60.0, 5e-3), (120.0, 2e-3), (180.0, 1e-3)];

pub(super) fn maps([c, x, y, z]: [usize; 4]) -> Subject<'static> {
    let n = c * x * y * z;
    let u = |seed| {
        values(n, seed)
            .iter()
            .map(|v| v.abs())
            .collect::<Vec<f32>>()
    };
    let map = |v: Vec<f32>| Array::owned(&[c, x, y, z], v).unwrap();
    let t1: Vec<f32> = u(2).iter().map(|v| 600.0 + 500.0 * v).collect();
    let t2: Vec<f32> = u(3).iter().map(|v| 40.0 + 30.0 * v).collect();
    subject(vec![
        ("pd", map(u(1)), Kind::Scalar),
        ("t1", map(t1), Kind::Scalar),
        ("t2", map(t2), Kind::Scalar),
    ])
}

/// The owner's draws as the binding replays them: per render, float32 `(re, im, u)`.
fn stage(given: Option<Vec<UlfDraws>>) -> Replaying<QmapUlf> {
    let f = |v: &[f32]| array(v.iter().map(|&x| f64::from(x)).collect(), true);
    let replay = given.map(|g| {
        let renders = (g.iter())
            .map(|d| Meta::Tuple(vec![f(&d.re), f(&d.im), f(&d.u)]))
            .collect();
        vec![("SimulateULFFromQMaps", "draws", Meta::List(renders))]
    });
    Replaying(ulf(), replay.unwrap_or_default())
}

pub(super) fn ulf() -> QmapUlf {
    QmapUlf {
        b0_source: 3.0,
        b0_target: 0.064,
        maps: ["pd".into(), "t1".into(), "t2".into()],
        output_image: "input".into(),
        render_target: true,
        target_image: "target".into(),
        beta: 0.35,
        gamma_t2: 0.05,
        tr: 500.0,
        te: 14.0,
        alpha: std::f64::consts::FRAC_PI_2,
        enable_noise: true,
        enable_emi: true,
        maxwell: false,
        thermal_scale: 1e-5,
        emi: EMI.to_vec(),
        run_seed: Some(4),
    }
}

fn f32s(s: &Subject<'_>, k: &str) -> Vec<f32> {
    s.image(k).unwrap().data().view::<f32>().unwrap().to_vec()
}

/// One render in float64 from the `(C, X, Y, Z)` maps, `d` in the owner's `(Z, C, X, Y)` order.
fn reference(s: &Subject<'_>, [c, x, y, z]: [usize; 4], b0: f64, d: &UlfDraws) -> Vec<f64> {
    let (pd, t1, t2) = (f32s(s, "pd"), f32s(s, "t1"), f32s(s, "t2"));
    let r = b0 / 3.0;
    let (a, tau) = (std::f64::consts::FRAC_PI_2, std::f64::consts::TAU);
    let sigma = 1e-5 / b0.powf(1.75);
    let j = EMI.len();
    let mut out = vec![0f64; c * x * y * z];
    for (zz, cc) in (0..z).flat_map(|zz| (0..c).map(move |cc| (zz, cc))) {
        let at = |xx: usize, yy: usize| ((cc * x + xx) * y + yy) * z + zz;
        let m: Vec<C64> = (0..x * y)
            .map(|q| {
                let i = at(q / y, q % y);
                let (e1, e2) = (
                    (-500.0 / (f64::from(t1[i]) * r.powf(0.35))).exp(),
                    (-14.0 / (f64::from(t2[i]) * r.powf(0.05))).exp(),
                );
                let v = f64::from(pd[i]) * a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1) * e2;
                C64::new(v, 0.0)
            })
            .collect();
        let mut k = dft2(&m, x, y, -1.0);
        let p0 = (zz * c + cc) * x * y;
        let u = &d.u[zz * (x + c) * j..(zz + 1) * (x + c) * j];
        for (q, kv) in k.iter_mut().enumerate() {
            let (xx, yy) = (q / y, q % y);
            *kv += C64::new(f64::from(d.re[p0 + q]), f64::from(d.im[p0 + q])) * sigma;
            for (t, &(f, amp)) in EMI.iter().enumerate() {
                let ph = tau * f64::from(u[xx * j + t] + u[x * j + cc * j + t]);
                let pos = f * 0.03;
                let kx = (yy as f64 - (y / 2) as f64) / y as f64;
                *kv += C64::from_polar(amp, ph - tau * pos * kx);
            }
        }
        for (q, v) in dft2(&k, x, y, 1.0).iter().enumerate() {
            out[at(q / y, q % y)] = crate::kernels::math::exact::cabs(*v);
        }
    }
    out
}

fn draws(n: usize, nu: usize, seed: u64) -> UlfDraws {
    let u = values(nu, seed + 2)
        .iter()
        .map(|v| v.abs().fract())
        .collect();
    UlfDraws {
        re: values(n, seed),
        im: values(n, seed + 1),
        u,
    }
}

#[test]
fn both_renders_match_a_float64_reference_on_odd_rectangular_maps() {
    for dims in [[2, 5, 7, 2], [1, 6, 3, 3]] {
        let [c, x, y, z] = dims;
        let (n, nu) = (c * x * y * z, z * (x + c) * EMI.len());
        let g = vec![draws(n, nu, 10), draws(n, nu, 20)];
        let mut s = maps(dims);
        stage(Some(g.clone()))
            .apply(&mut s, &mut ctx(false, 1))
            .unwrap();
        for (key, b0, d) in [("input", 0.064, &g[0]), ("target", 3.0, &g[1])] {
            let want = reference(&s, dims, b0, d);
            let got = f32s(&s, key);
            let peak = want.iter().fold(0f64, |m, v| m.max(*v));
            let err =
                (got.iter().zip(&want)).fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
            assert!(err <= 1e-5 * peak, "{key} {dims:?}: {err} of {peak}");
            let img = s.image(key).unwrap();
            assert!(img.kind == Kind::Scalar && img.domain == Domain::Image);
            assert_eq!(img.affine()[0][3], 0.0);
        }
    }
}

#[test]
fn renders_give_the_same_bytes_at_one_and_four_threads() {
    let dims = [2, 33, 20, 3];
    let run = |t| {
        let mut s = maps(dims);
        stage(None).apply(&mut s, &mut ctx(true, t)).unwrap();
        (f32s(&s, "input"), f32s(&s, "target"))
    };
    let (a, b) = (run(1), run(4));
    let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&a.0), bits(&b.0));
    assert_eq!(bits(&a.1), bits(&b.1));
    assert_ne!(bits(&a.0), bits(&a.1));
}

#[test]
fn a_draw_outside_a_draw_scope_raises() {
    let err = stage(None).apply(&mut maps([1, 4, 4, 1]), &mut ctx(false, 1));
    assert!(matches!(err, Err(Error::Runtime(m)) if m.contains("draw_scope")));
    let mut quiet = stage(None);
    quiet.0.enable_noise = false;
    quiet
        .apply(&mut maps([1, 4, 4, 1]), &mut ctx(false, 1))
        .unwrap();
}

#[test]
fn refusals_name_their_cause() {
    let msg = |st: Replaying<QmapUlf>, mut s: Subject<'static>| {
        st.apply(&mut s, &mut ctx(true, 1)).unwrap_err().to_string()
    };
    let mut mx = stage(None);
    mx.0.maxwell = true;
    assert!(msg(mx, maps([1, 4, 4, 1])).contains("enable_maxwell"));
    let mut wrong = stage(None);
    wrong.0.maps[2] = "t3".into();
    assert!(msg(wrong, maps([1, 4, 4, 1])).contains("missing ['t3']"));
    let sec = subject(vec![
        (
            "pd",
            Array::owned(&[1, 2, 2, 1], vec![1f32; 4]).unwrap(),
            Kind::Scalar,
        ),
        (
            "t1",
            Array::owned(&[1, 2, 2, 1], vec![1.2f32; 4]).unwrap(),
            Kind::Scalar,
        ),
        (
            "t2",
            Array::owned(&[1, 2, 2, 1], vec![80f32; 4]).unwrap(),
            Kind::Scalar,
        ),
    ]);
    assert!(msg(stage(None), sec).contains("its median is 1.2, outside [20.0, 20000.0]"));
    let short = vec![UlfDraws::default(), UlfDraws::default()];
    assert!(msg(stage(Some(short)), maps([1, 4, 4, 1])).contains("given draws of render 0"));
}
