use super::*;
use crate::solvers::field::kernels::dipole;
use crate::solvers::field::pc::basis;
use crate::solvers::space::Space;

const D: Dims = [24, 28, 26];

/// 1 inside the ellipsoid of radius `r` times the half extents.
fn ball(r: f64, at: [f64; 3]) -> Vec<f32> {
    let mut out = Vec::new();
    for z in 0..D[0] {
        for y in 0..D[1] {
            for x in 0..D[2] {
                let q = [z, y, x];
                let r2: f64 = (0..3)
                    .map(|a| {
                        let half = D[a] as f64 / 2.0;
                        ((q[a] as f64 - half - at[a]) / half).powi(2)
                    })
                    .sum();
                out.push(f32::from(u8::from(r2 < r * r)));
            }
        }
    }
    out
}

/// The field of the susceptibility `chi`, by the operator's own kernel on the host.
fn field_of(chi: &[f32]) -> Vec<C32> {
    let s = CpuSpace::new(1, 1);
    let k: Vec<f32> = dipole(D, [1.0; 3], [1.0, 0.0, 0.0])
        .iter()
        .map(|&v| v as f32)
        .collect();
    let mut x = CpuVector::Own(chi.iter().map(|&v| C32::new(v, 0.0)).collect());
    s.vfilter(D, &CpuWeights::In(&k), &mut x).unwrap();
    x.get().iter().map(|v| C32::new(v.re, 0.0)).collect()
}

const VOXEL: [&str; 3] = ["voxel_z", "voxel_y", "voxel_x"];

#[test]
fn pdf_removes_the_field_of_an_outside_source() {
    let mask = ball(0.6, [0.0; 3]);
    let source: Vec<f32> = ball(0.15, [9.0, 0.0, 0.0])
        .iter()
        .zip(&mask)
        .map(|(a, m)| a * (1.0 - m))
        .collect();
    let field = field_of(&source);
    let s = shape(1, D, vec![Input::Mask], true);
    let mut o: Vec<_> = VOXEL.map(|v| (v, Meta::Float(1.0))).to_vec();
    o.push(("tol", Meta::Float(1e-6)));
    o.push(("max_iter", Meta::Int(200)));
    let (out, stats) = run_one("pdf", &s, &field, Some(&mask), &o).unwrap();
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|v| f64::from(v * v)).sum::<f64>().sqrt();
    let left = norm(&mut out[0].iter().map(|v| v.re));
    let had = norm(&mut field.iter().zip(&mask).map(|(f, m)| f.re * m));
    assert!(left / had < 0.02, "{} of the background left, {stats:?}", left / had);
}

#[test]
fn vsharp_removes_a_harmonic_background_exactly() {
    let mask = ball(0.8, [0.0; 3]);
    let field: Vec<C32> = (0..mask.len())
        .map(|i| {
            let (z, y, x) = (i / (D[1] * D[2]), i / D[2] % D[1], i % D[2]);
            C32::new(0.3 * z as f32 - 0.2 * y as f32 + 0.1 * x as f32 + 2.0, 0.0)
        })
        .collect();
    let s = shape(1, D, vec![Input::Mask], true);
    let radii = Meta::List(vec![Meta::Int(2), Meta::Int(4)]);
    let (out, _) = run_one("vsharp", &s, &field, Some(&mask), &[("radii", radii)]).unwrap();
    let taken = out[1].iter().filter(|v| v.re == 1.0).count();
    assert!(taken > 500, "{taken}");
    assert!(out[0].iter().all(|v| v.re.abs() < 1e-5));
}

#[test]
fn the_static_tissue_polynomial_is_removed() {
    assert_eq!(basis(2, 1), [[0, 0, 0], [0, 0, 1], [0, 1, 0]]);
    assert_eq!((basis(2, 3).len(), basis(3, 2).len()), (10, 10));
    let (h, w) = (32, 24);
    let coord = |q: usize, n: usize| -1.0 + 2.0 * q as f32 / (n - 1) as f32;
    let flow = |i: usize| {
        let (y, x) = (i / w, i % w);
        if (12..18).contains(&y) && (8..14).contains(&x) { 0.7 } else { 0.0 }
    };
    let offset = |i: usize| {
        let (y, x) = (coord(i / w, h), coord(i % w, w));
        0.4 - 0.3 * y + 0.2 * x + 0.15 * x * y - 0.1 * y * y
    };
    let data: Vec<C32> = (0..h * w)
        .map(|i| C32::new(flow(i) + offset(i), 0.0))
        .collect();
    let mask: Vec<f32> = (0..h * w).map(|i| f32::from(u8::from(flow(i) == 0.0))).collect();
    let s = shape(1, [1, h, w], vec![Input::Mask], false);
    let o = [("order", Meta::Int(2))];
    let (out, _) = run_one("pc_background", &s, &data, Some(&mask), &o).unwrap();
    for i in 0..h * w {
        assert!((out[0][i].re - flow(i)).abs() < 1e-4, "{i}: {}", out[0][i].re);
    }
    let few: Vec<f32> = (0..h * w).map(|i| f32::from(u8::from(i < 40))).collect();
    let e = run_one("pc_background", &s, &data, Some(&few), &o).unwrap_err();
    assert!(e.to_string().contains("60 voxels"), "{e}");
}
