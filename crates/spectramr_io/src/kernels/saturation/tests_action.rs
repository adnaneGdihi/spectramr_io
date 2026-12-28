//! Acting on states against the matrices of the same cycles, and a series whose fields change.

use super::tests::{T1, T2, continuous, near};
use super::*;
use std::f64::consts::PI;
use std::time::Instant;

const NOE: [f64; 5] = [-1.75, -2.25, -2.75, -3.25, -3.75];

/// Amide, guanidinium, amine and the Overhauser lines.
fn solutes(count: usize) -> (Vec<Solute>, Vec<[f32; 2]>) {
    let mut lines = vec![(3.5, 0.1, 6.5e-4, 30.0), (2.0, 0.17, 1.8e-4, 1100.0)];
    lines.extend(NOE.map(|p| (p, 0.005, 9e-4, 16.0)));
    lines.push((3.0, 0.2, 1.8e-4, 5500.0));
    let of = |&(ppm, t2_s, ratio, rate): &(f64, f64, f32, f32)| {
        (
            Solute {
                ppm,
                t1_s: 1.3,
                t2_s,
            },
            [ratio, rate],
        )
    };
    lines[..count].iter().map(of).unzip()
}

fn gaussian(steps: usize) -> Vec<f64> {
    let at = |i: usize| ((i as f64 + 0.5) / steps as f64 - 0.5) * 6.0;
    let raw: Vec<f64> = (0..steps).map(|i| (-0.5 * at(i) * at(i)).exp()).collect();
    let rms = (raw.iter().map(|v| v * v).sum::<f64>() / steps as f64).sqrt();
    raw.iter().map(|v| v / rms).collect()
}

/// `(largest difference, seconds of the states, seconds of the matrices)` over two tissues.
fn compared(spec: &Spec, sizes: &[[f32; 2]]) -> (f64, f64, f64) {
    spec.check().unwrap();
    let mut worst = 0f64;
    let mut spent = [0.0; 2];
    for (t1, t2, bound) in [(1084.0, 69.0, 0.139), (1820.0, 99.0, 0.05)] {
        let mut pools = vec![bound, 23.0, 10.0, -2.34];
        pools.extend(sizes.iter().flatten());
        let maps = Maps {
            t1_ms: &[t1],
            t2_ms: &[t2],
            pd: &[1.0],
            ppm: &[0.0],
            b0_hz: &[37.0],
            b1: &[0.93],
            pools: &pools,
        };
        let mut cell = Cell::new(spec, &maps, 0).ok().flatten().unwrap();
        let mut got = [vec![0f32; spec.images.len()], vec![0f32; spec.images.len()]];
        for ((acts, out), spent) in [true, false].iter().zip(&mut got).zip(&mut spent) {
            let from = Instant::now();
            cell.run(spec, &maps, 0, *acts, out);
            *spent += from.elapsed().as_secs_f64();
        }
        for (a, b) in got[0].iter().zip(&got[1]) {
            assert!(a.is_finite(), "{a} {b}");
            worst = worst.max(f64::from((a - b).abs()));
        }
    }
    (worst, spent[0], spent[1])
}

#[test]
fn states_agree_with_the_matrices() {
    let mut worst = (0.0, String::new());
    for count in [0, 1, 7, 8] {
        let (lines, sizes) = solutes(count);
        for field_t in [1.5, 3.0, 7.0] {
            for (pulse_s, pulses, gap_s, tr_s) in [
                (0.010, 1, 0.0, 0.04),
                (0.100, 5, 0.1, 1.5),
                (0.030, 3, 0.002, 0.5),
            ] {
                for steady in [true, false] {
                    let offsets = [0.0, 0.4, -1.75, 3.5, -20.0];
                    let images: Vec<[f64; 2]> = [0.3, 2.0, 12.0]
                        .iter()
                        .flat_map(|b1| offsets.map(|o| [o, *b1]))
                        .chain([[3.5, 0.0]])
                        .collect();
                    let spec = Spec {
                        field_t,
                        solutes: lines.clone(),
                        bound_t1_s: 1.0,
                        lineshape: Lineshape::SuperLorentzian,
                        pulse: gaussian(32),
                        step_s: pulse_s / 32.0,
                        pulses,
                        gap_s,
                        delay_s: 0.003,
                        tr_s,
                        flip_deg: 20.0,
                        steady,
                        images,
                        fields: vec![],
                    };
                    let (d, fast, dense) = compared(&spec, &sizes);
                    let what = format!("{count} lines {field_t} T {pulses} x {pulse_s} s {steady}");
                    println!(
                        "{what}: {d:.1e}, {:.3} ms, {:.3} ms",
                        fast * 1e3,
                        dense * 1e3
                    );
                    if d > worst.0 {
                        worst = (d, what);
                    }
                }
            }
        }
    }
    assert!(worst.0 < 2e-7, "{worst:?}");
}

#[test]
fn the_state_goes_on_where_the_fields_of_the_next_image_differ() {
    // Without pools: full excitation by the share of B1+ of the image before, recovery, direct
    // saturation where the next one lies.
    let spec = Spec {
        step_s: 1e-9,
        tr_s: 0.7,
        fields: vec![0, 1, 0],
        ..continuous(vec![[2.0, 0.0]; 3])
    };
    let maps = |b1| Maps {
        t1_ms: &[T1],
        t2_ms: &[T2],
        pd: &[1.0],
        ppm: &[0.0],
        b0_hz: &[0.0, 40.0],
        b1,
        pools: &[0.0; 4],
    };
    let got = prepare(&spec, &maps(&[1.0, 0.5]), 1).unwrap();
    let e1 = (-0.7f64).exp();
    let first = 1.0 - e1;
    let second = 1.0 - e1 * (1.0 - first * (PI / 4.0).cos());
    for (g, want) in got.iter().zip([1.0, first, second]) {
        near(f64::from(*g), want, 1e-7);
    }
    let e = prepare(&spec, &maps(&[1.0]), 1).unwrap_err().to_string();
    assert!(e.contains("the fields 2 rows"), "{e}");
    let e = prepare(&spec, &maps(&[1.0, f32::NAN]), 1).unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
    for fields in [vec![0, 1], vec![0, 0, 3]] {
        let e = Spec {
            fields,
            ..spec.clone()
        };
        let e = e.check().unwrap_err().to_string();
        assert!(e.contains("each of the 3 images"), "{e}");
    }
}
