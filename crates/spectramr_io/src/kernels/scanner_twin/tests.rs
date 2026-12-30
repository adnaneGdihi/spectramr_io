use super::*;
use crate::kernels::bloch::{self, Contrast, Seq};
use crate::pulseq::{Axis, SpinEchoProtocol, read, timeline, write_spin_echo};

const N: usize = 8;

fn scan_plan(b_value: f64, tr_ms: f64, te_ms: f64) -> Plan {
    let p = SpinEchoProtocol {
        tr_ms,
        te_ms,
        matrix: (N, N),
        fov_mm: (224.0, 224.0),
        slice_mm: 5.0,
        dwell_us: 20.0,
        lines: (0..N).collect(),
        dummies: 2,
        b_value,
        b_axis: Axis::Y,
        max_grad_mt_m: 40.0,
        max_slew_t_m_s: 150.0,
        pulse_ms: 3.0,
    };
    let text = write_spin_echo(&p).unwrap();
    let t = timeline(&read(text.as_bytes()).unwrap()).unwrap();
    let g = Geometry {
        cells: (2 * N, 2 * N),
        fov_mm: (224.0, 224.0),
        slice_mm: 5.0,
        field_t: 3.0,
        adc_known: true,
        snr0: 12.0,
        noise_crossover_t: 0.0,
        defined_fov_m: None,
    };
    plan(&t, g).unwrap()
}

#[test]
fn the_signal_matches_the_closed_form_bloch_kernel() {
    // T2 = 400 ms keeps bloch.rs's 1e-6 s epsilon below the tolerance.
    // TR >> T1, where the spin echo's `1 - 2 E(TR - TE/2) + E(TR)` is `1 - E(TR)`.
    let (tr, te) = (20000.0, 90.0);
    for b in [0.0, 1000.0] {
        let p = scan_plan(b, tr, te);
        let n = p.g.cells();
        let (t1, t2, pd, adc) = (vec![800.0; n], vec![400.0; n], vec![0.7; n], vec![1e-3; n]);
        let (zero, one) = (vec![0.0; n], vec![1.0; n]);
        let o = Object {
            t1_ms: &t1,
            t2_ms: &t2,
            pd: &pd,
            adc: &adc,
            ppm: &zero,
            b0_hz: &zero,
            b1: &one,
            spread: None,
            tensor: None,
        };
        let (s, spread) = signal(&p, &o, 1).unwrap();
        assert!(spread < 1e-5, "{spread}");
        let seq = Seq {
            tr_ms: tr as f32,
            te_ms: te as f32,
            ti_ms: 0.0,
            alpha: std::f32::consts::FRAC_PI_2,
            b_value: p.lines[p.reference][1] as f32,
            adc: 1e-3,
        };
        let mut want = [0f32];
        bloch::synthesize(
            Contrast::DiffusionWeighted,
            &[0.7],
            &[800.0],
            &[400.0],
            &seq,
            &mut want,
        );
        let got = s[p.reference];
        assert!((got / want[0] - 1.0).abs() < 1e-5, "{got} {}", want[0]);
    }
}

#[test]
fn one_and_four_threads_give_the_same_bits() {
    let p = scan_plan(500.0, 4000.0, 90.0);
    let n = p.g.cells();
    let pd: Vec<f32> = (0..n).map(|i| (i % 7) as f32 / 7.0).collect();
    let (t1, t2, adc) = (vec![900.0; n], vec![70.0; n], vec![1e-3; n]);
    let (zero, one) = (vec![0.0; n], vec![1.0; n]);
    let o = Object {
        t1_ms: &t1,
        t2_ms: &t2,
        pd: &pd,
        adc: &adc,
        ppm: &zero,
        b0_hz: &zero,
        b1: &one,
        spread: None,
        tensor: None,
    };
    let coils = coil_maps(&p, 3, Some(9), true, 1).unwrap();
    for method in [Method::Separable, Method::Direct] {
        let mut a = simulate(&p, &o, &coils, method, 1).unwrap().kspace;
        let mut b = simulate(&p, &o, &coils, method, 4).unwrap().kspace;
        add_noise(&p, &mut a, 3, 1).unwrap();
        add_noise(&p, &mut b, 3, 4).unwrap();
        assert_eq!(a, b);
    }
}
