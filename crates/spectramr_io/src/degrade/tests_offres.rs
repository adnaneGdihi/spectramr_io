//! D59 `offres.rs`: the exact time-segmented reference, the draw scope, θ = 0 and the refusals
//! (parity with the owner's draws injected is in `native/tests/test_degrade_offres.py`).

use super::super::super::core::error::Error;
use super::super::super::core::meta::Meta;
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::masks::traj::{golden_angle_radial, ramp_dcf};
use super::super::smooth::smooth_field;
use super::super::tests::run;
use super::super::*;

type C64 = Complex<f64>;
const NAME: &str = "offres_blur_noncartesian";

/// Of the exact change's peak, the change `out - x` (measured <= 2.4e-5).
const EXACT_RTOL: f64 = 2e-4;

pub(super) fn cplx(n: usize, k: usize) -> Vec<C32> {
    (0..n)
        .map(|i| {
            C32::new(
                ((i * 37 % 23) as f32 - 7.0) * 0.3 + k as f32 * 0.1,
                ((i * 11 % 17) as f32 - 5.0) * 0.2,
            )
        })
        .collect()
}

pub(super) fn uniforms(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7919 + 13) % 1000) as f32 / 1000.0)
        .collect()
}

/// The owner's operator with every NUFFT an exact non-uniform DFT in float64 and the hat weights
/// taken over all `L` bins: `x + A0^H W (sum_l a_l A(x e^{-i ω τ_l}) - A0 x) / sum W`.
fn exact(x: &[C32], (h, w): (usize, usize), omega: &[f32], l: usize, t_ro: f64) -> Vec<C64> {
    let n = h.max(w);
    let spokes = (std::f64::consts::PI / 2.0 * n as f64).ceil() as usize;
    let tr = golden_angle_radial(n, spokes);
    let dcf = ramp_dcf(&tr, spokes);
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let t: Vec<f32> = linspace_f32(-std::f32::consts::PI, std::f32::consts::PI, n)
        .into_iter()
        .map(|v| v / two_pi * t_ro as f32)
        .collect();
    let tau = linspace_f32(t[0], t[n - 1], l);
    let step = f64::from(tau[1] - tau[0]) + 1e-8;
    let (c0, c1) = ((h / 2) as f64, (w / 2) as f64);
    let ph = |j: usize, p: usize| {
        let (i0, i1) = ((p / w) as f64 - c0, (p % w) as f64 - c1);
        f64::from(tr.kx[j]) * i0 + f64::from(tr.ky[j]) * i1
    };
    let xs: Vec<C64> = x
        .iter()
        .map(|v| C64::new(v.re.into(), v.im.into()))
        .collect();
    let dk: Vec<C64> = (0..tr.kx.len())
        .map(|j| {
            let a: Vec<f64> = tau
                .iter()
                .map(|&tl| (1.0 - (f64::from(t[j % n]) - f64::from(tl)).abs() / step).max(0.0))
                .collect();
            let sum: f64 = a.iter().sum::<f64>() + 1e-8;
            let (mut s, mut s0) = (C64::new(0.0, 0.0), C64::new(0.0, 0.0));
            for (p, v) in xs.iter().enumerate() {
                let e = C64::from_polar(1.0, -ph(j, p));
                s0 += v * e;
                for (al, &tl) in a.iter().zip(&tau) {
                    if *al != 0.0 {
                        let off = -f64::from(omega[p]) * f64::from(tl);
                        s += v * e * C64::from_polar(al / sum, off);
                    }
                }
            }
            (s - s0) * f64::from(dcf[j])
        })
        .collect();
    let g: f64 = dcf.iter().map(|&d| f64::from(d)).sum();
    (0..h * w)
        .map(|p| {
            let r = dk.iter().enumerate().fold(C64::new(0.0, 0.0), |a, (j, d)| {
                a + d * C64::from_polar(1.0, ph(j, p))
            });
            xs[p] + r / g
        })
        .collect()
}

#[test]
fn the_change_matches_the_exact_time_segmented_operator() {
    for ((b, c, h, w), theta) in [
        ((2, 2, 12, 10), 0.37),
        ((1, 1, 9, 13), 1.0),
        ((1, 2, 16, 16), 0.7),
    ] {
        let x = cplx(b * c * h * w, h);
        let u = uniforms(16 * b);
        let draws = Draws::new(vec![("rand".to_owned(), u.clone())]);
        let Data::Complex(got) = run(
            Source::Registry,
            NAME,
            [b, c, h, w],
            theta,
            Data::Complex(&x),
            &[],
            &draws,
            1,
        )
        .unwrap() else {
            unreachable!()
        };
        let scale = (2.0 * std::f64::consts::PI * (2.0 * theta / 5e-3)) as f32;
        let l = ((16.0 * 2.0 * theta).ceil() as usize + 1).max(2);
        let (mut worst, mut peak) = (0f64, 0f64);
        for s in 0..b {
            let om: Vec<f32> = smooth_field(&u[16 * s..][..16], 1.5, h, w, 1)
                .unwrap()
                .into_iter()
                .map(|v| scale * v)
                .collect();
            for k in 0..c {
                let at = (s * c + k) * h * w;
                let (xs, gs) = (&x[at..at + h * w], &got[at..at + h * w]);
                let want = exact(xs, (h, w), &om, l, 5e-3);
                for ((xi, gi), wi) in xs.iter().zip(gs).zip(&want) {
                    let xi = C64::new(xi.re.into(), xi.im.into());
                    let gi = C64::new(gi.re.into(), gi.im.into());
                    peak = peak.max(crate::kernels::math::exact::cabs(wi - xi));
                    worst = worst.max(crate::kernels::math::exact::cabs(gi - wi));
                }
            }
        }
        eprintln!(
            "D59 exact {b}x{c}x{h}x{w} theta {theta}: change error {:.2e} of its peak {peak:.3}",
            worst / peak
        );
        assert!(
            worst <= EXACT_RTOL * peak,
            "{h}x{w}: {} of the change",
            worst / peak
        );
    }
}

#[test]
fn a_draw_outside_a_draw_scope_raises_at_any_theta() {
    let (draws, inputs) = (Draws::default(), Inputs::new(vec![]).unwrap());
    for theta in [0.0, 0.5] {
        let ctx = Ctx {
            shape: [1, 1, 8, 6],
            theta,
            stream: None,
            threads: 1,
            pool: Pool::Call,
            draws: &draws,
            inputs: &inputs,
        };
        let mut buf = cplx(48, 0);
        let defaults = offres::OffresBlur {
            t_ro_ms: None,
            b0_map_hz: None,
            trajectory: None,
            readout_times_s: None,
            n_spokes: None,
            samples_per_spoke: None,
            max_cycles: 2.0,
        };
        let err = offres::offres_blur(&defaults, &ctx, &mut buf).unwrap_err();
        assert!(
            matches!(err, Error::Value(m) if m.contains("outside a draw scope")),
            "{theta}"
        );
    }
}

#[test]
fn zero_theta_is_x_and_reads_the_injected_draws() {
    let x = cplx(96, 1);
    let draws = Draws::new(vec![("rand".to_owned(), uniforms(32))]);
    let r = run(
        Source::Registry,
        NAME,
        [2, 1, 8, 6],
        0.0,
        Data::Complex(&x),
        &[],
        &draws,
        1,
    );
    assert!(matches!(r, Ok(Data::Complex(y)) if y == x.as_slice()));
}

#[test]
fn unserved_and_invalid_options_raise() {
    let x = cplx(48, 0);
    let d = Draws::default();
    let call = |opts: &[(String, Meta)]| {
        run(
            Source::Registry,
            NAME,
            [1, 1, 8, 6],
            0.5,
            Data::Complex(&x),
            opts,
            &d,
            1,
        )
        .err()
        .expect("refused")
    };
    let o = |k: &str, v: Meta| vec![(k.to_owned(), v)];
    for name in ["b0_map_hz", "trajectory", "readout_times_s"] {
        assert!(
            matches!(call(&o(name, Meta::Float(1.0))), Error::Value(m) if m.contains("is a tensor input"))
        );
        assert!(
            run(
                Source::Registry,
                NAME,
                [1, 1, 8, 6],
                0.5,
                Data::Complex(&x),
                &o(name, Meta::None),
                &d,
                1
            )
            .is_ok()
        );
    }
    for v in [
        Meta::Float(0.0),
        Meta::Int(-1),
        Meta::Bool(true),
        Meta::Str("5".into()),
    ] {
        assert!(
            matches!(call(&o("t_ro_ms", v)), Error::Value(m) if m.starts_with("t_ro_ms must be positive"))
        );
    }
    for (k, v) in [
        ("n_spokes", Meta::Int(0)),
        ("samples_per_spoke", Meta::Int(1)),
    ] {
        assert!(
            matches!(call(&o(k, v)), Error::Value(m) if m.contains("n_spokes >= 1 and samples_per_spoke >= 2"))
        );
    }
    assert!(
        matches!(call(&o("n_spokes", Meta::Float(2.5))), Error::Value(m) if m.contains("an integer"))
    );
    assert!(
        matches!(call(&o("max_cycles", Meta::Float(f64::INFINITY))), Error::Value(m) if m.contains("time segments"))
    );
}

#[test]
fn hat_weights_sum_to_one_and_reach_at_most_three_bins() {
    let t: Vec<f32> = linspace_f32(-0.5, 0.5, 37)
        .into_iter()
        .map(|v| v * 5e-3)
        .collect();
    let (_, by_seg) = offres::segment_weights(&t, 9);
    let mut sums = vec![0f64; t.len()];
    let mut hits = vec![0usize; t.len()];
    for seg in &by_seg {
        for &(p, v) in seg {
            sums[p] += f64::from(v);
            hits[p] += 1;
        }
    }
    assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-5), "{sums:?}");
    assert!(hits.iter().all(|&h| (1..=3).contains(&h)), "{hits:?}");
}
