//! `hardware_unwarp.rs` / `hardware_field.rs`: the field, fixed point and Jacobian of a known
//! harmonic, a scalar trilinear reference of the pull-back, the identity warp, the displacement
//! image, the refusals, and bytes independent of `chunk_size` and the thread count.

use super::super::super::core::error::Error;
use super::super::super::core::geometry::det3;
use super::super::super::core::half::F16;
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{DrawKey, Stage, StageCtx};
use super::hardware_field::{Block, Scratch, Tables, field, inv3, jacobian_det, observed};
use super::hardware_unwarp::HardwareUnwarp;

const AFF: [[f64; 4]; 4] = [
    [2.0, 0.0, 0.0, -7.0],
    [0.0, 1.5, 0.0, -4.0],
    [0.0, 0.0, 3.0, -6.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// `c grad(x^2 - y^2)` on the degree-2 monomials in the owner's order.
fn block(c: f64) -> Block {
    Block {
        exps: vec![
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2],
        ],
        poly: vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        coeffs: vec![c],
    }
}

fn stage(c: f64, jac: bool, chunk: i64) -> HardwareUnwarp {
    HardwareUnwarp {
        image_key: "input".into(),
        apply_jacobian: jac,
        displacement_key: "hardware_warp_displacement".into(),
        chunk_size: chunk,
        blocks: vec![block(c)],
        center: [0.5, -0.25, 1.0],
    }
}

fn ctx(threads: usize) -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    StageCtx::new(Ok(key), 0, threads)
}

fn subject(a: Array<'static>) -> Subject<'static> {
    let img = Image::held(a, AFF, Kind::Scalar, ImageDomain::Image).unwrap();
    Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap()
}

fn values(n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    Stream::from_seed(5).fill_normal_f32(0, &mut v).unwrap();
    v
}

#[test]
fn a_known_harmonic_has_its_field_fixed_point_and_jacobian() {
    let (c, b) = (0.01, vec![block(0.01)]);
    let t = Tables::new(&b);
    let mut vals = Scratch::default();
    let p = [3.0, -2.0, 5.0];
    assert_eq!(field(&b, &t, p, &mut vals), [c * 6.0, c * 4.0, 0.0]);
    let x = observed(&b, &t, p, &mut vals);
    let v = field(&b, &t, x, &mut vals);
    assert!((0..3).all(|q| (x[q] + v[q] - p[q]).abs() < 1e-9), "{x:?}");
    let det = jacobian_det(&b, &t, x, &mut vals);
    assert!((det - (1.0 + 2.0 * c) * (1.0 - 2.0 * c)).abs() < 1e-15);
    let m = [[2.0, 1.0, 0.0], [0.5, 3.0, -1.0], [0.0, 2.0, 4.0]];
    assert!((det3(&m) - 26.0).abs() < 1e-12);
    let inv = inv3(&m).unwrap();
    for (i, row) in m.iter().enumerate() {
        for (j, _) in inv.iter().enumerate() {
            let e: f64 = (0..3).map(|k| row[k] * inv[k][j]).sum();
            assert!((e - f64::from(u8::from(i == j))).abs() < 1e-14);
        }
    }
}

/// Trilinear border `align_corners=True` of `(I, J, K)` at voxel coordinates `q` in float64.
fn trilinear(x: &[f32], [ni, nj, nk]: [usize; 3], q: [f64; 3]) -> f64 {
    let n = [ni, nj, nk];
    let c = [0, 1, 2].map(|a| q[a].clamp(0.0, (n[a] - 1) as f64));
    let f = [0, 1, 2].map(|a| c[a].floor());
    let mut s = 0.0;
    for corner in 0..8 {
        let o = [corner >> 2 & 1, corner >> 1 & 1, corner & 1];
        let idx = [0, 1, 2].map(|a| (f[a] as usize + o[a]).min(n[a] - 1));
        let w: f64 = (0..3)
            .map(|a| {
                if o[a] == 1 {
                    c[a] - f[a]
                } else {
                    1.0 - (c[a] - f[a])
                }
            })
            .product();
        s += w * f64::from(x[(idx[0] * nj + idx[1]) * nk + idx[2]]);
    }
    s
}

#[test]
fn the_pull_back_matches_a_scalar_reference_with_and_without_the_jacobian() {
    let sh = [1, 5, 4, 6];
    let x = values(120);
    for jac in [false, true] {
        let st = stage(0.002, jac, 7);
        let mut s = subject(Array::owned(&sh, x.clone()).unwrap());
        st.apply(&mut s, &mut ctx(1)).unwrap();
        let got = s
            .image("input")
            .unwrap()
            .data()
            .view::<f32>()
            .unwrap()
            .to_vec();
        let (b, mut vals) = (st.blocks.clone(), Scratch::default());
        let t = Tables::new(&b);
        for (v, &g) in got.iter().enumerate() {
            let idx = [(v / 24) as f64, ((v / 6) % 4) as f64, (v % 6) as f64];
            let r = [0, 1, 2].map(|a| idx[a] * AFF[a][a] + AFF[a][3] - st.center[a]);
            let xo = observed(&b, &t, r, &mut vals);
            let q = [0, 1, 2].map(|a| idx[a] + (xo[a] - r[a]) / AFF[a][a]);
            let det = if jac {
                1.0 / jacobian_det(&b, &t, xo, &mut vals)
            } else {
                1.0
            };
            let want = trilinear(&x, [5, 4, 6], q) * det;
            assert!(
                (f64::from(g) - want).abs() < 2e-5,
                "voxel {v}: {g} vs {want}"
            );
        }
        let disp = s.image("hardware_warp_displacement").unwrap().data();
        assert_eq!(disp.shape(), &[3, 5, 4, 6]);
        assert_eq!(
            *s.image("hardware_warp_displacement").unwrap().affine(),
            AFF
        );
    }
}

#[test]
fn a_zero_warp_returns_the_input_and_a_zero_displacement() {
    let sh = [2, 3, 4, 5];
    let x = values(120);
    let mut s = subject(Array::owned(&sh, x.clone()).unwrap());
    stage(0.0, true, 65536).apply(&mut s, &mut ctx(1)).unwrap();
    let got = s
        .image("input")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    assert!(
        got.iter()
            .zip(&x)
            .all(|(&g, &w)| (g - w).abs() <= 1e-6 * w.abs().max(1.0))
    );
    let d = s.image("hardware_warp_displacement").unwrap().data();
    assert!(d.view::<f32>().unwrap().iter().all(|&v| v == 0.0));
}

#[test]
fn refusals_are_the_owners() {
    let e = |a: Array<'static>| {
        stage(0.0, false, 8)
            .apply(&mut subject(a), &mut ctx(1))
            .unwrap_err()
    };
    let thin = e(Array::owned(&[1, 1, 4, 5], vec![0f32; 20]).unwrap());
    assert!(
        thin.to_string()
            .contains("every spatial extent >= 2, got (1, 1, 4, 5)"),
        "{thin}"
    );
    let ints = e(Array::owned(&[1, 2, 2, 2], vec![1i64; 8]).unwrap());
    assert!(
        ints.to_string()
            .contains("\"grid_sampler3d_cpu\" not implemented for 'Long'"),
        "{ints}"
    );
    let half = e(Array::owned(&[1, 2, 2, 2], vec![F16::from_f32(1.0); 8]).unwrap());
    assert!(matches!(half, Error::Type(_)), "{half}");
    let mut s = subject(Array::owned(&[1, 2, 2, 2], vec![0f32; 8]).unwrap());
    let mut st = stage(0.0, false, 8);
    st.image_key = "target".into();
    let missing = st.apply(&mut s, &mut ctx(1)).unwrap_err();
    assert!(matches!(missing, Error::Key(_)) && missing.to_string().contains("no 'target' image"));
    st.image_key = "input".into();
    st.chunk_size = 0;
    assert!(
        st.apply(&mut s, &mut ctx(1))
            .unwrap_err()
            .to_string()
            .contains("chunk_size must be >= 1")
    );
}

#[test]
fn bytes_do_not_depend_on_chunk_size_or_threads() {
    let sh = [2, 64, 64, 40];
    let n: usize = sh.iter().product();
    let x = values(n);
    let run = |chunk: i64, t: usize| {
        let mut s = subject(Array::owned(&sh, x.clone()).unwrap());
        stage(0.003, true, chunk)
            .apply(&mut s, &mut ctx(t))
            .unwrap();
        let a = s.image("input").unwrap().data().bytes().to_vec();
        let b = s
            .image("hardware_warp_displacement")
            .unwrap()
            .data()
            .bytes()
            .to_vec();
        (a, b)
    };
    let base = run(65536, 1);
    assert!(base == run(65536, 4));
    assert!(base == run(1000, 4));
}
