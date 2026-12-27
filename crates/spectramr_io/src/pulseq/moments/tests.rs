use super::super::tests::protocol;
use super::super::{program_with, read, write_spin_echo};
use super::*;

fn close(a: &[f64], b: &[f64], tol: f64) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} against {y}");
    }
}

#[test]
fn the_moments_are_those_of_the_cut_waveform() {
    let p = protocol(16, 500.0);
    let seq = read(write_spin_echo(&p).unwrap().as_bytes()).unwrap();
    let cases = [
        ([0.0; 3], vec![]),
        ([3e-6, -2e-6, 5e-6], vec![]),
        ([3e-6, -2e-6, 5e-6], vec![(0.01, 0.01), (-0.004, 0.002)]),
    ];
    for (delay_s, eddy) in cases {
        // The cut follows the shortest term: one of no size makes it fine enough to compare to.
        let mut fine = eddy.clone();
        if !eddy.is_empty() {
            fine.push((1e-12, 1e-3));
        }
        let want = program_with(
            &seq,
            3.0,
            &Gradients {
                delay_s,
                eddy: fine,
            },
        )
        .unwrap();
        let got = moments(&seq, 3.0, &Gradients { delay_s, eddy }).unwrap();
        assert_eq!(got.periods.len(), want.periods.len());
        for (g, w) in got.periods.iter().zip(&want.periods) {
            // The largest moment is near 3e4 cycles/m; the cut waveform drops the last
            // 1e-6 of a decaying term.
            close(&g.q, &w.q, 2e-2);
            close(&g.m1, &w.m1, 1e-2 * w.dt_s);
            close(&[g.b], &[w.b], 1e-3 + 1e-5 * w.b);
            assert_eq!((g.dt_s, g.phase_rad), (w.dt_s, w.phase_rad));
            assert_eq!(g.readouts, w.readouts);
        }
        for (g, w) in got.readouts.iter().zip(&want.readouts) {
            assert_eq!((g.period, &g.t_s), (w.period, &w.t_s));
            g.q.iter().zip(&w.q).for_each(|(a, b)| close(a, b, 2e-2));
            close(&[g.b], &[w.b], 1e-3 + 1e-5 * w.b);
        }
    }
}

#[test]
fn a_moment_is_the_integral_of_the_lagging_waveform() {
    let pieces = [
        (0, 200_000_000, 0.0, 1e6),
        (200_000_000, 5_000_000_000, 1e6, 1e6),
        (5_000_000_000, 5_200_000_000, 1e6, 0.0),
    ];
    let eddy = [(0.01, 0.01), (-0.004, 0.3)];
    let curve = Curve::new(&pieces, 1e-5, &eddy);
    // Second-order steps of 1 us through the differential equation of every lag.
    let g = |t: f64| 1e6 * (t / 2e-4).min((5.2e-3 - t) / 2e-4).clamp(0.0, 1.0);
    let (h, mut lag, mut k, mut cursor) = (1e-6, [0.0f64; 2], 0.0, 0);
    for i in 0..40_000 {
        let t = i as f64 * h;
        for (l, e) in lag.iter_mut().zip(&eddy) {
            let step = g(t + h) - g(t);
            let middle = *l + 0.5 * (step - h * *l / e.1);
            k -= h * e.0 * middle;
            *l += step - h * middle / e.1;
        }
        k += h * g(t + 0.5 * h);
        if i % 997 == 0 {
            let got = curve.at(&mut cursor, (t + h + 1e-5) * 1e12);
            assert!((got - k).abs() <= 1e-3, "{t}: {got} against {k}");
        }
    }
}

#[test]
fn the_lag_at_a_pulse_is_the_integral_of_the_slopes_before_it() {
    let seq = read(write_spin_echo(&protocol(4, 500.0)).unwrap().as_bytes()).unwrap();
    let (delay_s, tau) = ([2e-6, 0.0, 0.0], [1e-3, 0.3]);
    let (t, got) = lags(&seq, delay_s, &tau).unwrap();
    let e = events(&seq).unwrap();
    let first = e.start[e.pulses[0].block] + e.pulses[0].center;
    assert_eq!(t.len(), e.pulses.len() + 1);
    assert!((t[t.len() - 1] - 2.0 * t[t.len() - 2] + t[t.len() - 3]).abs() < 1e-12);
    let mut most = 0.0f64;
    for a in 0..3 {
        let pieces = axis_pieces(&e, 0..seq.blocks.len(), 0, a);
        for (&t, row) in t.iter().zip(&got) {
            let now = t + sec(first);
            for (&tau, row) in tau.iter().zip(row) {
                let mut want = 0.0;
                for &(t0, t1, g0, g1) in &pieces {
                    let (t0, t1) = (sec(t0) + delay_s[a], sec(t1) + delay_s[a]);
                    let end = t1.min(now);
                    if end > t0 {
                        let decay = |t: f64| (-(now - t) / tau).exp();
                        want += (g1 - g0) / (t1 - t0) * tau * (decay(end) - decay(t0));
                    }
                }
                assert!((row[a] - want).abs() < 1.0, "{} against {want}", row[a]);
                most = most.max(want.abs());
            }
        }
    }
    assert!(most > 1e4, "{most}");
}
