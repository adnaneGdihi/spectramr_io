//! The Stream draws in distribution: exact budgets and ACS over many draws, uniform peripheries
//! by chi-square, and weighted first picks proportional to the owner's density.

use super::super::rng::Stream;
use super::family::Family;
use super::line_sets::LinePlan;
use super::rules::{AcsRule, acs_lines, budget, center_patch};

/// Pearson's statistic below a generous bound for `dof` (mean `dof`, sd `sqrt(2 dof)`).
fn chi2_ok(obs: &[f64], exp: &[f64]) -> bool {
    let stat: f64 = obs
        .iter()
        .zip(exp)
        .map(|(o, e)| (o - e) * (o - e) / e)
        .sum();
    let dof = (obs.len() - 1) as f64;
    stat < dof + 6.0 * (2.0 * dof).sqrt()
}

#[test]
fn random_cartesian_keeps_its_budget_and_disc_and_draws_the_rest_uniformly() {
    let (h, w, draws) = (24, 20, 3000);
    let f = Family::RandomCartesian {
        core_fraction: 0.05,
        fraction: 0.3,
    };
    let s = Stream::from_seed(3);
    let (_, inside) = super::points::core_disc(h, w, 0.05);
    let mut freq = vec![0f64; h * w];
    for i in 0..draws {
        let mut m = vec![0u8; h * w];
        f.mask_into(h, w, &f.draw(h, w, &s, i).unwrap(), &mut m)
            .unwrap();
        assert_eq!(m.iter().filter(|&&v| v != 0).count(), budget(h * w, 0.3));
        assert!(inside.iter().zip(&m).all(|(&c, &v)| !c || v != 0));
        m.iter()
            .zip(freq.iter_mut())
            .for_each(|(&v, f)| *f += f64::from(v));
    }
    let outer: Vec<f64> = (0..h * w)
        .filter(|&i| !inside[i])
        .map(|i| freq[i])
        .collect();
    let mean = outer.iter().sum::<f64>() / outer.len() as f64;
    assert!(chi2_ok(&outer, &vec![mean; outer.len()]));
}

#[test]
fn uniform_cartesian_realises_its_lines_and_band_exactly() {
    let (h, w) = (40, 32);
    let f = Family::UniformCartesian {
        rows: false,
        center_fraction: 0.1,
        fraction: 0.25,
    };
    let s = Stream::from_seed(9);
    let band = acs_lines(w, 0.1, AcsRule::RoundFromEdge { min: 1 });
    let mut freq = vec![0f64; w];
    for i in 0..4000 {
        let mut m = vec![0u8; h * w];
        f.mask_into(h, w, &f.draw(h, w, &s, i).unwrap(), &mut m)
            .unwrap();
        let cols: Vec<bool> = (0..w).map(|c| m[c] != 0).collect();
        assert_eq!(cols.iter().filter(|&&c| c).count(), 8); // 8 lines, and 320 bins needs no top-up
        assert!(band.clone().all(|c| cols[c]));
        cols.iter()
            .zip(freq.iter_mut())
            .for_each(|(&c, f)| *f += f64::from(u8::from(c)));
    }
    let outer: Vec<f64> = (0..w)
        .filter(|c| !band.contains(c))
        .map(|c| freq[c])
        .collect();
    let mean = outer.iter().sum::<f64>() / outer.len() as f64;
    assert!(chi2_ok(&outer, &vec![mean; outer.len()]));
}

#[test]
fn loader_lines_count_band_plus_outer_over_r() {
    let s = Stream::from_seed(4);
    for (n, cf, r) in [(256, 0.08, 4.0), (255, 0.08, 3.5), (64, 0.0, 8.0)] {
        let plan = LinePlan::loader(n, cf, r, None);
        let expect = plan.band.len() + ((n - plan.band.len()) as f64 / r) as usize;
        for i in 0..50 {
            let mut l = vec![0u8; n];
            plan.lines_into(&plan.draw(&s, i).unwrap(), &mut l).unwrap();
            assert_eq!(l.iter().filter(|&&v| v != 0).count(), expect);
        }
    }
}

#[test]
fn weighted_first_picks_follow_the_owner_density() {
    let n = 40;
    let plan = LinePlan::variable_density(n, 0.1, 2.0, 2.0);
    let w = plan.weights.clone().unwrap();
    let total: f64 = w.iter().sum();
    let s = Stream::from_seed(12);
    let mut first = vec![0f64; w.len()];
    let draws = 20_000;
    for i in 0..draws {
        let c = plan.draw(&s, i).unwrap()[0] as usize;
        first[c] += 1.0;
    }
    let keep: Vec<usize> = (0..w.len())
        .filter(|&k| w[k] / total * draws as f64 >= 5.0)
        .collect();
    let obs: Vec<f64> = keep.iter().map(|&k| first[k]).collect();
    let exp: Vec<f64> = keep.iter().map(|&k| w[k] / total * draws as f64).collect();
    let scale = obs.iter().sum::<f64>() / exp.iter().sum::<f64>();
    assert!(chi2_ok(
        &obs,
        &exp.iter().map(|e| e * scale).collect::<Vec<_>>()
    ));
}

#[test]
fn low_pass_and_partial_fourier_are_deterministic_with_the_owner_counts() {
    let mut a = vec![0u8; 64 * 64];
    assert_eq!(center_patch(&mut a, 64, 64, 0.1).unwrap(), 20 * 20); // round(64 * 0.316) = 20
    let f = Family::PartialFourier {
        rows: true,
        pf_fraction: 0.75,
        center_fraction: 0.0,
    };
    let mut m = vec![0u8; 64 * 10];
    f.mask_into(64, 10, &Default::default(), &mut m).unwrap();
    assert_eq!(m.iter().filter(|&&v| v != 0).count(), 48 * 10);
}
