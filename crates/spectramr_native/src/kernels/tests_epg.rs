//! `epg.rs` against `epg.simulate_full_epg_fse` on every row of `tests/goldens/epg_golden.tsv`
//! (`gen_epg_golden.py`).
//!
//! The bound, to first order: echo `n` (1-based) is a sum over coherence pathways, each a product
//! of at most `3n + 1` transcendental values (two relaxations and one mixing coefficient per
//! echo, one excitation factor) and of at most `8n + 2` roundings. libm and SLEEF each round a
//! transcendental within an ulp, so the two values differ by at most `δ = 2^-22` relative, and
//! `|Δ echo_n| <= ((3n + 1) δ + (8n + 2) u) Σ|path|`, `u = 2^-24`; `Σ|path|` is the same
//! recursion run on the coefficients' magnitudes ([`Coefs::abs`]).

use super::epg::{Coefs, Epg, FseTrain};

const GOLDEN: &str = include_str!("../../../../tests/goldens/epg_golden.tsv");

fn f32_of(hex: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(hex, 16).unwrap())
}

#[test]
fn every_golden_row_matches_the_owner_within_the_derived_bound() {
    let (delta, u) = (2f64.powi(-22), 2f64.powi(-24));
    let (mut rows, mut echoes, mut bitwise, mut worst) = (0, 0, 0, 0f64);
    for line in GOLDEN.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [rho, t1, t2, b1] = [0, 1, 2, 3].map(|i| f32_of(f[i]));
        let [ex, rf, esp] = [4, 5, 6].map(|i| f[i].parse::<f64>().unwrap());
        let (etl, states): (usize, usize) = (f[7].parse().unwrap(), f[8].parse().unwrap());
        let want: Vec<f32> = f[9..].iter().map(|h| f32_of(h)).collect();
        assert_eq!(want.len(), etl, "{line}");
        let train = FseTrain {
            num_states: states,
            ..FseTrain::new(ex, rf, etl, esp)
        };
        let mut epg = Epg::new(train).unwrap();
        let (mut got, mut mag) = (vec![0f32; etl], vec![0f32; etl]);
        epg.echoes(rho, t1, t2, b1, &mut got);
        epg.run(&Coefs::new(&train, rho, t1, t2, b1).abs(), &mut mag);
        for (n, ((&g, &w), &m)) in got.iter().zip(&want).zip(&mag).enumerate() {
            let k = (n + 1) as f64;
            let tol = ((3.0 * k + 1.0) * delta + (8.0 * k + 2.0) * u) * f64::from(m);
            let err = (f64::from(g) - f64::from(w)).abs();
            assert!(
                err <= tol,
                "{line}: echo {n} got {g:e} want {w:e} (tol {tol:e})"
            );
            worst = worst.max(if tol > 0.0 { err / tol } else { 0.0 });
            bitwise += usize::from(g.to_bits() == w.to_bits());
            echoes += 1;
        }
        rows += 1;
    }
    eprintln!(
        "epg golden: {rows} rows, {echoes} echoes, {bitwise} bitwise, worst {worst:.3} of the bound"
    );
    assert!(rows >= 200);
}

#[test]
fn an_ideal_cpmg_train_decays_as_t2() {
    // 90/180 with b1 = 1: echo n is exp(-n esp / t2) up to the float32 angle's sin.
    let mut e = vec![0f32; 8];
    Epg::new(FseTrain::new(90.0, 180.0, 8, 10.0))
        .unwrap()
        .echoes(1.0, 1e9, 50.0, 1.0, &mut e);
    for (n, v) in e.iter().enumerate() {
        let want = (-((n + 1) as f64) * 10.0 / 50.0).exp();
        assert!((f64::from(*v).abs() - want).abs() < 1e-5, "{n} {v} {want}");
    }
}

#[test]
fn zero_states_are_refused() {
    let t = FseTrain {
        num_states: 0,
        ..FseTrain::new(90.0, 180.0, 4, 10.0)
    };
    assert!(Epg::new(t).is_err());
}
