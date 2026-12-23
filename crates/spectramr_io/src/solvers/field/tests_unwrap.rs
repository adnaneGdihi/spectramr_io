use super::*;

/// A smooth phase of about 20 pi range with neighbour steps below pi.
fn ramp([d, h, w]: Dims) -> Vec<f64> {
    let mut out = Vec::new();
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let (z, y, x) = (
                    z as f64 / d as f64,
                    y as f64 / h as f64,
                    x as f64 / w as f64,
                );
                out.push(28.0 * x * x + 30.0 * y + 3.0 * z);
            }
        }
    }
    out
}

fn phasors(phi: &[f64]) -> Vec<C32> {
    phi.iter()
        .map(|&v| C32::new(v.cos() as f32, v.sin() as f32))
        .collect()
}

/// `max |a - b|` after removing the mean difference.
fn spread(a: &[C32], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| f64::from(a.re) - b).collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max)
}

#[test]
fn a_smooth_phase_is_recovered_in_two_and_three_dimensions() {
    for (name, d, coupled) in [
        ("unwrap_ls", [1, 64, 48], false),
        ("unwrap_ls_3d", [12, 40, 32], true),
    ] {
        let phi = ramp(d);
        let z = phasors(&phi);
        let s = shape(1, d, vec![], coupled);
        for congruent in [false, true] {
            let o = [("congruent", Meta::Bool(congruent))];
            let (out, _) = run_one(name, &s, &z, None, &o).unwrap();
            let err = spread(&out[0], &phi);
            assert!(err < 2e-4, "{name} congruent={congruent}: {err}");
            assert_eq!(out[1][0].re, 0.0, "{name}: residues");
            if congruent {
                for (t, z) in out[0].iter().zip(&z) {
                    let turns = (f64::from(t.re) - f64::from(z.arg())) / (2.0 * PI);
                    assert!((turns - turns.round()).abs() < 1e-5);
                }
            }
        }
    }
}

#[test]
fn a_vortex_has_residues() {
    let (h, w) = (16, 16);
    let z: Vec<C32> = (0..h * w)
        .map(|i| {
            let (y, x) = ((i / w) as f64 - 7.5, (i % w) as f64 - 7.5);
            let a = y.atan2(x);
            C32::new(a.cos() as f32, a.sin() as f32)
        })
        .collect();
    let s = shape(1, [1, h, w], vec![], false);
    let (out, _) = run_one("unwrap_ls", &s, &z, None, &[]).unwrap();
    assert_eq!(out[1][0].re, 1.0);
}

#[test]
fn the_laplacian_form_returns_a_periodic_phase_of_small_steps() {
    let d = [1, 32, 32];
    let phi: Vec<f64> = (0..32 * 32)
        .map(|i| 0.5 * (2.0 * PI * (i % 32) as f64 / 32.0).sin())
        .collect();
    let s = shape(1, d, vec![], false);
    let o = [("rhs", Meta::Str("laplacian".into()))];
    let (out, _) = run_one("unwrap_ls", &s, &phasors(&phi), None, &o).unwrap();
    // sin(d) stands for d: third order in the step of 0.1 rad.
    assert!(spread(&out[0], &phi) < 2e-3);
}

#[test]
fn velocity_past_the_venc_is_unwrapped() {
    let d = [8, 24, 24];
    let venc = 100.0;
    let mut v = Vec::new();
    for t in 0..d[0] {
        for y in 0..d[1] {
            for x in 0..d[2] {
                let r2 = ((y as f64 - 11.5).powi(2) + (x as f64 - 11.5).powi(2)) / 30.0;
                let pulse = 1.0 - (2.0 * PI * t as f64 / d[0] as f64).cos();
                v.push(80.0 * pulse * (-r2).exp());
            }
        }
    }
    let wrapped: Vec<C32> = v
        .iter()
        .map(|&v: &f64| {
            let w = v - 2.0 * venc * ((v + venc) / (2.0 * venc)).floor();
            C32::new(w as f32, 0.0)
        })
        .collect();
    assert!(v.iter().any(|&v| v > 1.5 * venc));
    let s = shape(1, d, vec![], true);
    let o = [("venc", Meta::Float(venc))];
    let (out, _) = run_one("pc_unwrap", &s, &wrapped, None, &o).unwrap();
    let want: Vec<C32> = v.iter().map(|&v| C32::new(v as f32, 0.0)).collect();
    assert!(
        max_off(&out[0], &want) < 1e-3,
        "{}",
        max_off(&out[0], &want)
    );
}

#[test]
fn zeroed_data_is_refused_and_a_zero_item_has_no_signal() {
    let (h, w) = (16, 16);
    let s = shape(2, [1, h, w], vec![], false);
    let mut z = phasors(&vec![0.3; 2 * h * w]);
    z[h * w..].fill(C32::default());
    let (_, stats) = run_one("unwrap_ls", &s, &z, None, &[]).unwrap();
    assert!(
        stats.contains(&crate::solvers::space::status::NO_SIGNAL),
        "{stats:?}"
    );
    z[3] = C32::default();
    let e = run_one("unwrap_ls", &s, &z, None, &[]).unwrap_err();
    assert!(e.to_string().contains("item 0"), "{e}");
}
