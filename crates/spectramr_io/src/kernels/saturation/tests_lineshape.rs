//! The lineshapes against their integral and their area.

use super::Lineshape;
use super::tests::near;
use std::f64::consts::{PI, TAU};

#[test]
fn lineshapes_have_unit_area_and_the_super_lorentzian_its_integral() {
    let t2 = 10e-6;
    for shape in [Lineshape::Gaussian, Lineshape::Lorentzian] {
        let (n, top) = (400_000, 4e7);
        let h = 2.0 * top / n as f64;
        let sum: f64 = (0..n)
            .map(|i| shape.g(-top + (i as f64 + 0.5) * h, t2))
            .sum();
        near(sum * h * TAU, 1.0, 1e-3);
    }
    for hz in [1000.0, 2500.0, 1e4, 5e4] {
        let n = 2_000_000;
        let sum: f64 = (0..n)
            .map(|i| {
                let u = (f64::from(i) + 0.5) / f64::from(n);
                let v = 3.0 * u * u - 1.0;
                let a = TAU * hz * t2 / v;
                (2.0 / PI).sqrt() * t2 / v.abs() * (-2.0 * a * a).exp()
            })
            .sum();
        let want = sum / f64::from(n);
        near(Lineshape::SuperLorentzian.g(hz, t2) / want, 1.0, 2e-5);
    }
    // Continuous, flat at the centre and symmetric.
    let g = |hz: f64| Lineshape::SuperLorentzian.g(hz, t2);
    near(g(999.999) / g(1000.001), 1.0, 1e-5);
    near(g(1.0) / g(0.0), 1.0, 1e-5);
    assert_eq!(g(300.0), g(-300.0));
}
