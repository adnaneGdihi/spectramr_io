//! The ported kernels: thread-count independence, batch invariance, non-finite input, and
//! scalar references for the ops whose arithmetic has no FFT.
//! `imperfect_inversion` needs `qmaps` inputs `run` does not pass: `test_degrade_catalogue2.py` covers it.

use super::tests::run;
use super::*;

const REGISTRY: &[&str] = &[
    "complex_gaussian",
    "rician",
    "bias",
    "receiver_gain_drift",
    "adc_clipping",
    "adc_quantization",
    "coil_dropout",
    "nyquist_ghost",
    "partial_fourier",
    "cartesian_undersamp",
    "spike",
    "gibbs",
    "t2star_blur",
    "resolution_snr",
    "antialias_rolloff",
    "recon_apodization",
    "zero_fill_interp",
    "vd_cartesian",
    "translation_drift",
    "sudden_motion",
    "random_motion",
    "stimulated_echo",
    "iq_ghost",
    "concomitant_phase",
    "eddy",
    "gradient_delay",
    "coil_miscal",
    "mechanical_vibration",
    "emi",
    "vd_undersamp",
    "correlated_coil_noise",
    "emi_burst",
    "fov_foldover",
    "rigid_motion",
    "pulsatile_motion",
    "radial_undersamp",
    "flow_ghosts",
    "b0",
    "respiratory_motion",
    "local_intermittent_motion",
    "b0_geometric_distortion",
    "chemical_shift",
    "b0_drift",
    "susceptibility",
    "b1_transmit",
    "dielectric_b1",
    "metal_artifact",
    "geometric_warp",
    "slice_pve",
    "tse_t2_blur",
    "t1_shot_blur",
    "offres_blur_noncartesian",
    "flow_voids",
    "gradient_nonlinearity",
    "gradwarp_residual",
    "gradient_scaling_drift",
    "imperfect_fat_sat",
    "sar_limited_flip",
    "cs_recon_artifacts",
];
const CORE: &[&str] = &[
    "gaussian_noise",
    "rician_noise",
    "bias_field",
    "gamma",
    "contrast",
    "kspace_undersample",
    "gaussian_blur",
    "motion",
];

fn cplx(n: usize) -> Vec<C32> {
    (0..n)
        .map(|i| {
            C32::new(
                ((i * 37 % 23) as f32 - 7.0) * 0.3,
                ((i * 11 % 17) as f32 - 5.0) * 0.2,
            )
        })
        .collect()
}

fn all_ops() -> Vec<(Source, &'static str)> {
    let r = REGISTRY.iter().map(|&n| (Source::Registry, n));
    r.chain(CORE.iter().map(|&n| (Source::Core, n))).collect()
}

pub(super) fn bits(d: Data) -> Vec<u32> {
    match d {
        Data::Complex(z) => z
            .iter()
            .flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
            .collect(),
        Data::Real(x) => x.iter().map(|v| v.to_bits()).collect(),
    }
}

#[test]
fn thread_count_does_not_change_a_bit() {
    // 2 x 2 x 96 x 128 = 49152 elements: three CHUNKs, so threads split the work.
    let shape = [2, 2, 96, 128];
    let x = cplx(49152);
    let xr: Vec<f32> = x.iter().map(|z| z.re).collect();
    let d = Draws::default();
    for (s, name) in all_ops() {
        for input in [Data::Complex(&x), Data::Real(&xr)] {
            let one = bits(run(s, name, shape, 0.6, input, &[], &d, 1).unwrap());
            for t in [3, 4, 7] {
                assert_eq!(
                    one,
                    bits(run(s, name, shape, 0.6, input, &[], &d, t).unwrap()),
                    "{name} {t}"
                );
            }
        }
    }
}

#[test]
fn a_sample_does_not_depend_on_the_batch() {
    let x = cplx(2 * 2 * 12 * 10);
    let d = Draws::default();
    for &name in REGISTRY {
        let two = bits(
            run(
                Source::Registry,
                name,
                [2, 2, 12, 10],
                0.6,
                Data::Complex(&x),
                &[],
                &d,
                2,
            )
            .unwrap(),
        );
        let one = bits(
            run(
                Source::Registry,
                name,
                [1, 2, 12, 10],
                0.6,
                Data::Complex(&x[..240]),
                &[],
                &d,
                1,
            )
            .unwrap(),
        );
        assert_eq!(&two[..480], one.as_slice(), "{name}");
    }
}

#[test]
fn non_finite_input_never_panics() {
    let mut x = cplx(448);
    x[3] = C32::new(f32::NAN, 1.0);
    x[7] = C32::new(f32::INFINITY, -0.0);
    x[100] = C32::new(-0.0, f32::NEG_INFINITY);
    let xr: Vec<f32> = x.iter().map(|z| z.re).collect();
    let d = Draws::default();
    for (s, name) in all_ops() {
        for theta in [0.0, 0.5, 1.0, f64::NAN] {
            for input in [Data::Complex(&x), Data::Real(&xr)] {
                // 14 x 16 planes: gaussian_blur's radius at θ = 1 (13) stays below both sides.
                // core θ is not clamped: a NaN θ raises where the owner's int(round(.)) does.
                if let Err(e) = run(s, name, [1, 2, 16, 14], theta, input, &[], &d, 2) {
                    assert!(s == Source::Core && theta.is_nan(), "{name} {e:?}");
                }
            }
        }
    }
}

#[test]
fn rician_and_core_noise_match_a_scalar_reference() {
    let x = [0.0f32, -1.5, 2.0, 4.0, 0.5, -3.0];
    let (e1, e2) = (
        vec![0.3f32, -1.2, 0.7, 0.1, 2.0, -0.4],
        vec![-0.8f32, 0.2, 1.1, -0.6, 0.9, 0.05],
    );
    let draws = Draws::new(vec![
        ("eta1".into(), e1.clone()),
        ("eta2".into(), e2.clone()),
    ]);
    let y = run(
        Source::Registry,
        "rician",
        [2, 1, 1, 3],
        0.5,
        Data::Real(&x),
        &[],
        &draws,
        1,
    )
    .unwrap();
    let Data::Real(y) = y else { unreachable!() };
    for b in 0..2 {
        let s = &x[3 * b..3 * b + 3];
        let mut sorted = s.to_vec();
        sorted.sort_by(f32::total_cmp);
        let pos = 0.99f32 * 2.0;
        let (lo, w) = (pos.floor() as usize, pos - pos.floor());
        let p99 = sorted[lo] + w * (sorted[lo + 1] - sorted[lo]);
        let sigma = 0.15f32 * p99.max(1e-12);
        for j in 0..3 {
            let i = 3 * b + j;
            let (u, v) = (x[i] + e1[i] * sigma, e2[i] * sigma);
            assert!(
                (y[i] - (u * u + v * v).sqrt()).abs() <= 1e-6 * (1.0 + y[i].abs()),
                "{i}"
            );
        }
    }
    let n = vec![0.5f32, -0.25, 1.0, 0.0, -2.0, 0.75];
    let draws = Draws::new(vec![("re".into(), n.clone())]);
    let y = run(
        Source::Core,
        "gaussian_noise",
        [2, 1, 1, 3],
        0.4,
        Data::Real(&x),
        &[],
        &draws,
        1,
    )
    .unwrap();
    let Data::Real(y) = y else { unreachable!() };
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / 6.0;
    let sd = (x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / 5.0)
        .sqrt();
    let sigma = (0.3 * 0.4 * f64::from(sd as f32)).max(0.05 * 0.4) as f32;
    for i in 0..6 {
        assert_eq!(y[i], x[i] + sigma * n[i], "{i}");
    }
}

#[test]
fn gain_drift_keeps_the_centre_line() {
    let (h, w) = (12usize, 10usize);
    let x = cplx(h * w);
    let d = Draws::new(vec![("rand".into(), vec![0.7, 0.3])]);
    let Data::Complex(y) = run(
        Source::Registry,
        "receiver_gain_drift",
        [1, 1, h, w],
        1.0,
        Data::Complex(&x),
        &[],
        &d,
        1,
    )
    .unwrap() else {
        unreachable!()
    };
    let (mut kx, mut ky) = (x.clone(), y.to_vec());
    for k in [&mut kx, &mut ky] {
        super::super::kernels::fft::transform_threads(
            None,
            k,
            &[1, h, w],
            &[1, 2],
            super::super::kernels::fft::Dir::Forward,
            super::super::kernels::fft::Conv::Centred,
            1,
        )
        .unwrap();
    }
    let c = (h / 2) * w;
    for j in 0..w {
        assert!(
            crate::kernels::math::exact::cabs(kx[c + j] - ky[c + j])
                <= 1e-5 * (1.0 + crate::kernels::math::exact::cabs(kx[c + j]))
        );
    }
    // Lines at or after t0 = 0.3 carry the 6 dB step (u0 = 0.7: +1 stage) on the drift.
    let ratio = crate::kernels::math::exact::cabs(ky[w + 1] / kx[w + 1]);
    assert!(
        (ratio - (1.0 + 0.05 / 12.0) / (2.0 * (1.0 + 0.05 * 0.5))).abs() < 1e-4,
        "{ratio}"
    );
}

#[test]
fn a_zero_dimension_is_rejected() {
    let d = Draws::default();
    for shape in [[0, 1, 4, 4], [1, 0, 4, 4], [1, 1, 0, 4], [1, 1, 4, 0]] {
        for name in ["b0_drift", "susceptibility", "gibbs"] {
            let e = run(
                Source::Registry,
                name,
                shape,
                0.5,
                Data::Complex(&[]),
                &[],
                &d,
                1,
            );
            assert!(matches!(e, Err(Error::Value(_))), "{name} {shape:?}");
        }
    }
}
