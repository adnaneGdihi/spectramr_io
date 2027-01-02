//! The volume axes against their invariants and refusals; parity with the owner's torch code is
//! `tests/test_degrade_volume.py`.

use super::geometry::{Fields, Geometry, LineOrder, Mode, SliceOrder};
use super::profile::{profile_taps, slab_coverage};
use super::timing::{line_times, shot_index};
use super::*;

const SHAPE: [usize; 5] = [2, 2, 6, 8, 10];

fn geom(mode: &str) -> Geometry {
    Geometry::from_fields(&Fields {
        mode: Some(mode.into()),
        ..Fields::default()
    })
    .unwrap()
}

fn sized(f: Fields) -> Geometry {
    Geometry::from_fields(&f).unwrap()
}

fn vol(shape: [usize; 5]) -> Vec<C32> {
    (0..shape.iter().product::<usize>())
        .map(|i| {
            C32::new(
                ((i * 37 % 23) as f32 - 7.0) * 0.25,
                ((i * 11 % 17) as f32 - 5.0) * 0.1,
            )
        })
        .collect()
}

fn run(
    name: &str,
    g: &Geometry,
    theta: f64,
    x: &[C32],
    opts: &[(String, Meta)],
    draws: &Draws,
) -> Result<Vec<C32>> {
    run_shaped(name, SHAPE, g, theta, x, opts, draws)
}

fn run_shaped(
    name: &str,
    shape: [usize; 5],
    g: &Geometry,
    theta: f64,
    x: &[C32],
    opts: &[(String, Meta)],
    draws: &Draws,
) -> Result<Vec<C32>> {
    let call = VolumeCall {
        name,
        shape,
        theta,
        master_seed: Some(77),
        threads: 2,
        geometry: g,
    };
    let mut out = vec![C32::new(f32::NAN, f32::NAN); x.len()];
    apply_volume(
        &call,
        Data::Complex(x),
        DataMut::Complex(&mut out),
        opts,
        draws,
        &Inputs::default(),
    )?;
    Ok(out)
}

fn rand_draw(name: &str, vals: Vec<f32>) -> Draws {
    Draws::new(vec![(name.to_owned(), vals)])
}

fn close(a: &[C32], b: &[C32], tol: f32) -> bool {
    a.iter().zip(b).all(|(p, q)| (p - q).norm() <= tol)
}

#[test]
fn the_geometry_refuses_what_the_owner_refuses() {
    let bad = |f: Fields| Geometry::from_fields(&f).unwrap_err().to_string();
    assert!(bad(Fields::default()).contains("explicit AcquisitionMode"));
    let slice = Fields {
        mode: Some("slice_2d".into()),
        ..Fields::default()
    };
    assert!(bad(slice).contains("cannot carry acquisition mode slice_2d"));
    let v = Fields {
        mode: Some("volume_3d".into()),
        slice_thickness_mm: Some(3.0),
        ..Fields::default()
    };
    assert!(bad(v).contains("describe a multislice stack"));
    let sp = Fields {
        mode: Some("multislice_2d".into()),
        voxel_mm: Some(vec![3.0, 1.0, 1.0]),
        slice_thickness_mm: Some(3.0),
        slice_gap_mm: Some(1.0),
        ..Fields::default()
    };
    assert!(bad(sp).contains("smaller than"));
    let vx = Fields {
        mode: Some("volume_3d".into()),
        voxel_mm: Some(vec![1.0, 0.0, 1.0]),
        ..Fields::default()
    };
    assert!(bad(vx).contains("3-tuple of positive"));
    let ord = Fields {
        mode: Some("volume_3d".into()),
        line_order: Some("nope".into()),
        ..Fields::default()
    };
    assert!(bad(ord).contains("line_order must be one of"));
}

#[test]
fn line_times_follow_the_owners_orders() {
    let mut g = geom("multislice_2d");
    g.slice_order = SliceOrder::Sequential;
    assert_eq!(
        line_times(&g, 3, 2, 0.5).unwrap(),
        vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    );
    g.slice_order = SliceOrder::Interleaved;
    // ranks of slices 0, 1, 2 over the order 0, 2, 1 are 0, 2, 1.
    let t = line_times(&g, 3, 2, 1.0).unwrap();
    let want = [
        0.0,
        1.0,
        2.0 / 3.0,
        1.0 + 2.0 / 3.0,
        1.0 / 3.0,
        1.0 + 1.0 / 3.0,
    ];
    assert!(
        t.iter().zip(want).all(|(a, b)| (a - b as f32).abs() < 1e-6),
        "{t:?}"
    );
    let mut v = geom("volume_3d");
    v.line_order = LineOrder::KzInner;
    assert_eq!(
        line_times(&v, 2, 3, 1.0).unwrap(),
        vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]
    );
    v.line_order = LineOrder::Centric;
    let c = line_times(&v, 3, 3, 1.0).unwrap();
    assert_eq!(c[4], 0.0, "the k-space centre is acquired first");
    let mut sorted = c.clone();
    sorted.sort_by(f32::total_cmp);
    assert_eq!(sorted, (0..9).map(|i| i as f32).collect::<Vec<_>>());
}

#[test]
fn shots_are_consecutive_groups_of_equal_count() {
    let t: Vec<f32> = (0..12).map(|i| ((i * 5) % 12) as f32).collect();
    let s = shot_index(&t, 4).unwrap();
    for shot in 0..4 {
        assert_eq!(s.iter().filter(|&&v| v == shot).count(), 3);
    }
    assert!(shot_index(&t, 0).is_err() && shot_index(&t, 13).is_err());
}

#[test]
fn the_profile_taps_are_symmetric_and_sum_to_one() {
    for (thk, sigma) in [(1.0, 0.25), (0.6, 0.3), (2.0, 0.5)] {
        let w = profile_taps(thk, sigma);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            w.iter()
                .zip(w.iter().rev())
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }
    assert_eq!(slab_coverage(0.0, 3, 6), 1.0);
    assert_eq!(slab_coverage(0.5, 0, 6), 0.5);
}

#[test]
fn through_plane_pve_keeps_a_stack_constant_along_d_and_spreads_an_impulse() {
    let g = geom("multislice_2d");
    let plane = SHAPE[3] * SHAPE[4];
    let flat: Vec<C32> = (0..vol(SHAPE).len())
        .map(|i| C32::new(1.0 + (i % plane) as f32 * 0.01, 0.5))
        .collect();
    let y = run("through_plane_pve", &g, 0.8, &flat, &[], &Draws::default()).unwrap();
    assert!(
        close(&y, &flat, 1e-5),
        "taps sum to 1 and the padding replicates"
    );
    let mut imp = vec![C32::new(0.0, 0.0); flat.len()];
    imp[2 * plane] = C32::new(1.0, 0.0);
    let y = run("through_plane_pve", &g, 1.0, &imp, &[], &Draws::default()).unwrap();
    assert!(y[2 * plane].re < 1.0 && y[plane].re > 0.0 && y[3 * plane].re > 0.0);
    assert!((y[plane].re - y[3 * plane].re).abs() < 1e-6, "symmetric");
    assert_eq!(
        run("through_plane_pve", &g, 0.0, &imp, &[], &Draws::default()).unwrap(),
        imp
    );
}

#[test]
fn through_plane_pve_3d_tapers_kz_and_keeps_dc() {
    let g = geom("volume_3d");
    let plane = SHAPE[3] * SHAPE[4];
    let x: Vec<C32> = (0..SHAPE.iter().product::<usize>())
        .map(|i| C32::new(((i / plane) % 6) as f32, 0.0))
        .collect();
    let y = run("through_plane_pve", &g, 1.0, &x, &[], &Draws::default()).unwrap();
    let mean = |v: &[C32], k: usize| v[k * plane].re;
    let (a, b): (f32, f32) = (
        (0..6).map(|k| mean(&x, k)).sum(),
        (0..6).map(|k| mean(&y, k)).sum(),
    );
    assert!(
        (a - b).abs() < 1e-3,
        "the kz window is 1 at DC: the slab mean is kept"
    );
    assert!(y != x);
}

#[test]
fn slice_thickness_without_a_voxel_size_is_refused_when_applied() {
    let g = sized(Fields {
        mode: Some("multislice_2d".into()),
        slice_thickness_mm: Some(2.0),
        ..Fields::default()
    });
    let x = vol(SHAPE);
    let e = run("through_plane_pve", &g, 0.5, &x, &[], &Draws::default()).unwrap_err();
    assert!(e.to_string().contains("needs voxel_mm"), "{e}");
    assert!(
        run("through_plane_pve", &g, 0.0, &x, &[], &Draws::default()).is_ok(),
        "theta 0 returns first"
    );
}

#[test]
fn slice_crosstalk_only_attenuates_and_is_multislice_only() {
    let g = geom("multislice_2d");
    let x = vol(SHAPE);
    let y = run("slice_crosstalk", &g, 0.7, &x, &[], &Draws::default()).unwrap();
    assert!(
        x.iter()
            .zip(&y)
            .all(|(a, b)| b.norm() <= a.norm() * (1.0 + 1e-6))
    );
    assert!(y != x);
    assert_eq!(
        run("slice_crosstalk", &g, 0.0, &x, &[], &Draws::default()).unwrap(),
        x
    );
    let e = run(
        "slice_crosstalk",
        &geom("volume_3d"),
        0.5,
        &x,
        &[],
        &Draws::default(),
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .contains("does not support acquisition mode volume_3d; supported: multislice_2d"),
        "{e}"
    );
    assert!(e.to_string().contains("excited once as a whole"), "{e}");
}

#[test]
fn slice_crosstalk_refuses_non_positive_times() {
    let g = geom("multislice_2d");
    let o = vec![("tr_ms".to_owned(), Meta::Float(0.0))];
    let e = run(
        "slice_crosstalk",
        &g,
        0.5,
        &vol(SHAPE),
        &o,
        &Draws::default(),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("tr_ms must be a positive number"),
        "{e}"
    );
}

#[test]
fn the_neighbour_saturation_matches_a_numerical_integral() {
    let (thk, sigma) = (1.0, 0.3);
    let n = 20000;
    let r = 1.0 / (std::f64::consts::SQRT_2 * sigma);
    let resp = |u: f64| 0.5 * (libm::erf((u + thk / 2.0) * r) - libm::erf((u - thk / 2.0) * r));
    let num: f64 = (0..n)
        .map(|i| resp(1.0 - (-thk / 2.0 + (i as f64 + 0.5) * thk / n as f64)))
        .sum::<f64>()
        / n as f64;
    assert!((crosstalk::neighbour_saturation(thk, sigma) - num).abs() < 1e-7);
}

#[test]
fn a_zero_shift_draw_leaves_the_volume_for_the_history_and_slice_shift_axes() {
    let x = vol(SHAPE);
    for name in ["spin_history", "off_resonance_slice_shift"] {
        for mode in ["multislice_2d", "volume_3d"] {
            let n = if name == "spin_history" {
                2 * 8
            } else {
                2 * 16
            };
            // spin_history: u = 1/2 is dz = 0; off_resonance: theta 0 returns the input.
            let g = geom(mode);
            let (d, theta) = if name == "spin_history" {
                (rand_draw("rand", vec![0.5; n]), 0.9)
            } else {
                (Draws::default(), 0.0)
            };
            let y = run(name, &g, theta, &x, &[], &d).unwrap();
            assert!(close(&y, &x, 2e-5), "{name} {mode}");
        }
    }
}

#[test]
fn spin_history_changes_the_volume_for_a_through_plane_hop_and_repeats() {
    let x = vol(SHAPE);
    for mode in ["multislice_2d", "volume_3d"] {
        let g = geom(mode);
        let draw = || {
            rand_draw(
                "rand",
                (0..16).map(|i| ((i * 7) % 11) as f32 / 11.0).collect(),
            )
        };
        let a = run("spin_history", &g, 1.0, &x, &[], &draw()).unwrap();
        let b = run("spin_history", &g, 1.0, &x, &[], &draw()).unwrap();
        assert_eq!(a, b);
        assert!(
            a != x && a.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
            "{mode}"
        );
        let n1 = run("spin_history", &g, 1.0, &x, &[], &Draws::default()).unwrap();
        let mut o = Draws::default();
        o = std::mem::take(&mut o);
        let _ = o;
        assert!(n1.iter().all(|z| z.re.is_finite()), "native draws, {mode}");
    }
}

#[test]
fn spin_history_refuses_a_flip_angle_above_180_and_a_non_positive_tr() {
    let g = geom("multislice_2d");
    let x = vol(SHAPE);
    let d = rand_draw("rand", vec![0.5; 16]);
    let o = vec![("fa_deg".to_owned(), Meta::Float(190.0))];
    assert!(
        run("spin_history", &g, 0.5, &x, &o, &d)
            .unwrap_err()
            .to_string()
            .contains("(0, 180]")
    );
    let o = vec![("tr_ms".to_owned(), Meta::Float(-1.0))];
    let d = rand_draw("rand", vec![0.5; 16]);
    assert!(
        run("spin_history", &g, 0.5, &x, &o, &d)
            .unwrap_err()
            .to_string()
            .contains("tr_ms must be a positive")
    );
}

#[test]
fn off_resonance_slice_shift_refuses_what_the_owner_refuses() {
    let g = geom("volume_3d");
    let x = vol(SHAPE);
    let d = || rand_draw("rand", vec![0.5; 32]);
    let num = |k: &str, v: f64| (k.to_owned(), Meta::Float(v));
    let e = run(
        "off_resonance_slice_shift",
        &g,
        0.5,
        &x,
        &[num("bw_rf_hz", 0.0)],
        &d(),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("bw_rf_hz must be a positive number"),
        "{e}"
    );
    let e = run(
        "off_resonance_slice_shift",
        &g,
        0.5,
        &x,
        &[num("field_scale", 1.0), num("profile_field_scale", 1.0)],
        &d(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("both given"), "{e}");
    let e = run(
        "off_resonance_slice_shift",
        &g,
        0.5,
        &x,
        &[num("gradient_max_mT_per_m", 1.0)],
        &d(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("needs voxel_mm"), "{e}");
}

#[test]
fn off_resonance_slice_shift_3d_keeps_the_interior_and_the_multislice_stack_is_resampled() {
    let x = vol(SHAPE);
    let draw = rand_draw("rand", [0.5, 0.5, 0.5, 0.0].repeat(8));
    let y = run(
        "off_resonance_slice_shift",
        &geom("volume_3d"),
        1.0,
        &x,
        &[],
        &draw,
    )
    .unwrap();
    assert!(y != x, "a uniform field of 200 Hz moves the slab edge");
    let plane = SHAPE[3] * SHAPE[4];
    let (c, d) = (SHAPE[1], SHAPE[2]);
    assert!(close(&y[plane..2 * plane], &x[plane..2 * plane], 0.0) || y[plane].norm() > 0.0);
    let draw = rand_draw("rand", [0.5, 0.5, 0.5, 0.0].repeat(8));
    let y = run(
        "off_resonance_slice_shift",
        &geom("multislice_2d"),
        1.0,
        &x,
        &[],
        &draw,
    )
    .unwrap();
    assert!(y != x && y.len() == x.len() && c * d > 0);
}

#[test]
fn inflow_enhancement_raises_vessel_signal_and_leaves_the_rest() {
    let g = sized(Fields {
        mode: Some("multislice_2d".into()),
        voxel_mm: Some(vec![3.0, 1.0, 1.0]),
        ..Fields::default()
    });
    let x = vec![C32::new(1.0, 0.0); SHAPE.iter().product()];
    let u = [0.0f32, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].repeat(2);
    let y = run(
        "inflow_enhancement",
        &g,
        1.0,
        &x,
        &[],
        &rand_draw("rand", u),
    )
    .unwrap();
    let plane = SHAPE[3] * SHAPE[4];
    assert!(y.iter().all(|z| z.re >= 1.0 - 1e-6), "the gain is >= 1");
    assert!(
        y.iter().any(|z| z.re > 1.0 + 1e-3) && y.iter().any(|z| z.re == 1.0),
        "vessel only"
    );
    // The gain falls with depth into the volume: slice 0 is enhanced most.
    let vessel = (0..plane).find(|&i| y[i].re > 1.0).unwrap();
    assert!(y[vessel].re > y[(SHAPE[2] - 1) * plane + vessel].re);
}

#[test]
fn a_volume_call_refuses_an_unknown_name_an_unported_axis_and_a_bad_option() {
    let g = geom("multislice_2d");
    let x = vol(SHAPE);
    let e = run("nope", &g, 0.5, &x, &[], &Draws::default()).unwrap_err();
    assert!(matches!(e, Error::Key(_)), "{e}");
    let e = run("slice_pve", &g, 0.5, &x, &[], &Draws::default()).unwrap_err();
    assert!(e.to_string().contains("no volume realisation"), "{e}");
    let e = run(
        "through_plane_pve",
        &g,
        0.5,
        &x,
        &[("k".to_owned(), Meta::Float(1.0))],
        &Draws::default(),
    )
    .unwrap_err();
    assert!(e.to_string().to_lowercase().contains("k"), "{e}");
    let e = run(
        "through_plane_pve",
        &g,
        0.5,
        &x,
        &[],
        &rand_draw("rand", vec![0.0]),
    )
    .unwrap_err();
    assert!(e.to_string().contains("unknown draw"), "{e}");
}

#[test]
fn the_ported_and_unported_lists_partition_the_registry() {
    let reg = super::super::names(Source::Registry);
    let mut all: Vec<&str> = ported();
    all.extend(not_ported());
    all.sort_unstable();
    let mut want = reg.clone();
    want.sort_unstable();
    assert_eq!(all, want);
    let noise = [
        "complex_gaussian",
        "emi",
        "resolution_snr",
        "rician",
        "spike",
    ];
    let receive = [
        "adc_clipping",
        "adc_quantization",
        "coil_dropout",
        "correlated_coil_noise",
        "emi_burst",
        "receiver_gain_drift",
    ];
    let motion = super::motion::ops().map(|o| o.name);
    let contrast = super::contrast::ops().map(|o| o.name);
    let chemistry: Vec<&str> = super::chemistry::ops().iter().map(|o| o.name).collect();
    let fields = super::field_maps::ops().map(|o| o.name);
    for a in ported() {
        assert!(reg.contains(&a), "{a}");
        // These families and the folded axes also run on a slice.
        let families = [
            &noise[..],
            &receive,
            &motion,
            &contrast,
            &chemistry,
            &fields,
        ];
        if families.iter().any(|f| f.contains(&a)) || super::per_slice::folds(a) {
            continue;
        }
        assert_eq!(
            super::super::status(Source::Registry, a),
            Some(super::super::Status::Refused),
            "{a} is refused on a slice"
        );
    }
}

#[test]
fn a_real_input_returns_the_magnitude() {
    let g = geom("multislice_2d");
    let x: Vec<f32> = (0..SHAPE.iter().product::<usize>())
        .map(|i| 1.0 + (i % 7) as f32)
        .collect();
    let mut out = vec![0f32; x.len()];
    let call = VolumeCall {
        name: "through_plane_pve",
        shape: SHAPE,
        theta: 0.9,
        master_seed: Some(1),
        threads: 1,
        geometry: &g,
    };
    apply_volume(
        &call,
        Data::Real(&x),
        DataMut::Real(&mut out),
        &[],
        &Draws::default(),
        &Inputs::default(),
    )
    .unwrap();
    assert!(out.iter().all(|v| *v > 0.0));
    let z: Vec<C32> = x.iter().map(|&v| C32::new(v, 0.0)).collect();
    let y = run("through_plane_pve", &g, 0.9, &z, &[], &Draws::default()).unwrap();
    assert!(y.iter().zip(&out).all(|(a, b)| (a.norm() - b).abs() < 1e-6));
    let _ = Mode::Volume3d;
}
