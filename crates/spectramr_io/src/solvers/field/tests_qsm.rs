use super::*;
use crate::solvers::field::dipole::Dipole;
use crate::solvers::field::kernels::dipole;
use crate::solvers::ops::Operator;
use crate::solvers::space::Space;

const DIMS: Dims = [8, 12, 10];
const VOXEL: [f64; 3] = [2.0, 1.0, 1.0];

fn geometry(extra: &[(&'static str, Meta)]) -> Vec<(&'static str, Meta)> {
    let mut o: Vec<_> = ["voxel_z", "voxel_y", "voxel_x"]
        .into_iter()
        .zip(VOXEL.map(Meta::Float))
        .collect();
    o.extend_from_slice(extra);
    o
}

/// `D(k)` of the single frequency `k` for `b` on the slice axis.
fn kernel_at(k: [i32; 3]) -> f64 {
    let f: Vec<f64> = (0..3)
        .map(|a| f64::from(k[a]) / (DIMS[a] as f64 * VOXEL[a]))
        .collect();
    1.0 / 3.0 - f[0] * f[0] / f.iter().map(|v| v * v).sum::<f64>()
}

#[test]
fn the_dipole_operator_has_its_adjoint_and_its_eigenvalue() {
    let g = Grid {
        items: 1,
        frames: DIMS[0],
        h: DIMS[1],
        w: DIMS[2],
    };
    let n = g.n();
    let s = CpuSpace::new(1, 1);
    let kernel = dipole(DIMS, VOXEL, [1.0, 0.0, 0.0], 1).unwrap();
    let mask: Vec<f32> = (0..n).map(|i| (i % 3 != 0) as u8 as f32).collect();
    let weights = CpuWeights::In(&mask);
    let lead = Lead {
        items: 1,
        frames: DIMS[0],
    };
    let mut a = Dipole::new(&s, g, &kernel, (&weights, lead), false).unwrap();
    let (x, y) = (draw(1, n), draw(2, n));
    let (vx, vy) = (CpuVector::In(&x), CpuVector::In(&y));
    let (mut ax, mut ay) = (s.vector(n).unwrap(), s.vector(n).unwrap());
    a.forward(&s, &vx, &mut ax).unwrap();
    a.adjoint(&s, &vy, &mut ay).unwrap();
    let inner = |a: &[C32], b: &[C32]| {
        a.iter().zip(b).fold((0.0, 0.0), |(r, i), (a, b)| {
            let z = a.conj() * b;
            (r + f64::from(z.re), i + f64::from(z.im))
        })
    };
    let (l, r) = (inner(ax.get(), &y), inner(&x, ay.get()));
    assert!(
        (l.0 - r.0).abs() < 1e-5 && (l.1 - r.1).abs() < 1e-5,
        "{l:?} {r:?}"
    );
    // Without a mask, one frequency is scaled by D.
    let ones = vec![1.0f32; n];
    let all = CpuWeights::In(&ones);
    let mut a = Dipole::new(&s, g, &kernel, (&all, lead), false).unwrap();
    let k = [1, 2, 3];
    let w = wave(DIMS, k);
    let mut out = s.vector(n).unwrap();
    a.forward(&s, &CpuVector::In(&w), &mut out).unwrap();
    let want: Vec<C32> = w.iter().map(|v| v * kernel_at(k) as f32).collect();
    assert!(max_off(out.get(), &want) < 1e-6);
}

#[test]
fn dipole_inversion_of_one_frequency_is_the_closed_form() {
    let k = [1, 2, 3];
    let chi = wave(DIMS, k);
    let d = kernel_at(k);
    assert!(d.abs() > 0.1);
    let field: Vec<C32> = chi.iter().map(|v| v * d as f32).collect();
    let s = shape(1, DIMS, vec![Input::Mask], true);
    let (out, stats) = run_one("qsm_tkd", &s, &field, None, &geometry(&[])).unwrap();
    assert!(max_off(&out[0], &chi) < 1e-5);
    assert_eq!(stats[0], 1.0);
    let beta = 0.05;
    let e: f64 = (0..3)
        .map(|a| 2.0 - 2.0 * (2.0 * PI * f64::from(k[a]) / DIMS[a] as f64).cos())
        .sum();
    let opts = geometry(&[("beta", Meta::Float(beta))]);
    let (out, _) = run_one("qsm_l2", &s, &field, None, &opts).unwrap();
    let want: Vec<C32> = chi
        .iter()
        .map(|v| v * (d * d / (d * d + beta * e)) as f32)
        .collect();
    assert!(max_off(&out[0], &want) < 1e-5);
}

#[test]
fn a_volume_method_refuses_what_it_cannot_answer() {
    let s = shape(1, DIMS, vec![Input::Mask], true);
    let n = DIMS.iter().product();
    let field = wave(DIMS, [1, 2, 3]);
    let fail = |y: &[C32], mask: Option<&[f32]>, o: &[(&str, Meta)]| {
        run_one("qsm_tkd", &s, y, mask, o)
            .expect_err("must refuse")
            .to_string()
    };
    let g = geometry(&[]);
    assert!(fail(&field, Some(&vec![0.0; n]), &g).contains("no sample"));
    let zero = vec![C32::default(); n];
    let (out, stats) = run_one("qsm_tkd", &s, &zero, None, &g).unwrap();
    assert_eq!(stats[0], crate::solvers::space::status::NO_SIGNAL);
    assert!(out[0].iter().all(|v| v.re == 0.0));
    let odd: Vec<C32> = field.iter().map(|v| v + C32::new(0.0, 1.0)).collect();
    assert!(fail(&odd, None, &g).contains("imaginary"));
    assert!(fail(&field, None, &[]).contains("voxel_z"));
    let tilted = geometry(&[("b0_y", Meta::Float(1.0))]);
    assert!(fail(&field, None, &tilted).contains("unit norm"));
    let flat = shape(1, [1, 12, 10], vec![Input::Mask], true);
    let e = run_one("qsm_tkd", &flat, &field[..120], None, &g).unwrap_err();
    assert!(e.to_string().contains("D >= 2"));
}

#[test]
fn a_tilted_field_gives_a_real_operator() {
    let d = [16, 20, 18];
    for degrees in [20.0f64, 45.0] {
        let t = degrees.to_radians();
        let b = [t.cos(), t.sin(), 0.0];
        let k: Vec<f32> = crate::solvers::field::kernels::dipole(d, [2.0, 1.0, 1.0], b, 2)
            .unwrap()
            .iter()
            .map(|&v| v as f32)
            .collect();
        let s = CpuSpace::new(1, 1);
        let mut x = CpuVector::Own(
            draw(3, d.iter().product())
                .iter()
                .map(|v| C32::new(v.re, 0.0))
                .collect(),
        );
        s.vfilter(d, &CpuWeights::In(&k), &mut x).unwrap();
        let worst = x.get().iter().map(|v| v.im.abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "{degrees}: {worst}");
    }
}
