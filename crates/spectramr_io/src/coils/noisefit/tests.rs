//! The fit on synthetic multicoil k-space with a known `Sigma_n`: recovery, thread independence
//! and the planted violations (each must turn the recovery check red).

use super::*;
use crate::kernels::fft::{Dir, fft2c};

const C: usize = 4;
const SIGMA: [(f64, f64); 16] = [
    (1.0, 0.0),
    (0.3, 0.2),
    (0.1, -0.1),
    (0.0, 0.05),
    (0.3, -0.2),
    (1.4, 0.0),
    (0.2, 0.1),
    (-0.1, 0.0),
    (0.1, 0.1),
    (0.2, -0.1),
    (0.8, 0.0),
    (0.15, 0.05),
    (0.0, -0.05),
    (-0.1, 0.0),
    (0.15, -0.05),
    (1.2, 0.0),
];

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

fn sigma() -> Vec<C64> {
    SIGMA.iter().map(|&(r, i)| C64::new(r, i)).collect()
}

/// Lower Cholesky factor of the Hermitian positive definite `sigma()`.
fn chol() -> Vec<C64> {
    let mut l = vec![C64::default(); C * C];
    let a = sigma();
    for i in 0..C {
        for j in 0..=i {
            let s: C64 = (0..j).map(|k| l[i * C + k] * l[j * C + k].conj()).sum();
            l[i * C + j] = if i == j {
                C64::new((a[i * C + i].re - s.re).sqrt(), 0.0)
            } else {
                (a[i * C + j] - s) / l[j * C + j].re
            };
        }
    }
    l
}

/// Noisy k-space `(S, C, H, W)`: smooth complex coil images of a smooth object, complex noise of
/// covariance `sigma()` per pixel, columns outside `cols` zeroed.
fn kspace(
    s: usize,
    (h, w): (usize, usize),
    amp: f64,
    cols: &[bool],
    seed: u64,
) -> Vec<Complex<f32>> {
    let mut rng = Rng(seed);
    let l = chol();
    let mut img = vec![Complex::<f64>::default(); s * C * h * w];
    for si in 0..s {
        for y in 0..h {
            for x in 0..w {
                let (fy, fx) = (y as f64 / h as f64 - 0.5, x as f64 / w as f64 - 0.5);
                let obj = amp
                    * (1.2 - 6.0 * (fy * fy + fx * fx)).max(0.0)
                    * (1.0 + 0.3 * (9.0 * fx).sin());
                let wn: Vec<C64> = (0..C)
                    .map(|_| C64::new(rng.normal(), rng.normal()) * 0.5f64.sqrt())
                    .collect();
                for ch in 0..C {
                    let a = ch as f64 * 1.7 + si as f64 * 0.01;
                    let sens = (-((fy - 0.35 * a.cos()).powi(2) + (fx - 0.35 * a.sin()).powi(2))
                        * 4.0)
                        .exp();
                    let n: C64 = (0..=ch).map(|k| l[ch * C + k] * wn[k]).sum();
                    img[((si * C + ch) * h + y) * w + x] = C64::from_polar(sens, a + fx) * obj + n;
                }
            }
        }
    }
    fft2c(&mut img, (h, w, 1), Dir::Forward, 1).unwrap();
    img.iter()
        .enumerate()
        .map(|(i, z)| {
            if cols[i % w] {
                Complex::new(z.re as f32, z.im as f32)
            } else {
                Complex::default()
            }
        })
        .collect()
}

fn band(w: usize, first: usize, last: usize) -> Vec<bool> {
    (0..w).map(|i| (first..=last).contains(&i)).collect()
}

fn fit(
    k: &[Complex<f32>],
    s: usize,
    (h, w): (usize, usize),
    sup: &[bool],
    p: Policy,
    t: usize,
) -> Result<Fit> {
    fit_host(
        k,
        (s, C, h, w),
        sup,
        p,
        &Calibration::default(),
        MAX_CONDITION,
        t,
    )
}

/// Largest entry error relative to the largest `Sigma` entry.
fn error(est: &[C64]) -> f64 {
    let top = sigma().iter().map(|z| z.norm()).fold(0.0, f64::max);
    est.iter()
        .zip(sigma())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
        / top
}

const SHAPE: (usize, usize) = (64, 64);

#[test]
fn recovers_the_known_covariance_of_a_band_support() {
    let sup = band(64, 8, 55);
    let k = kspace(2, SHAPE, 16.0, &sup, 1);
    let f = fit(&k, 2, SHAPE, &sup, Policy::Band, 1).unwrap();
    assert!((f.fit_fraction - 48.0 / 64.0).abs() < 1e-15 && !f.restricted);
    // amplitude 16 sits on the plateau of the owner's error (0.0235 here, 0.022-0.027 from 12 to
    // 32); at 8 the ESPIRiT calibration is noise-limited and the owner itself gives 0.062
    let e = error(&f.covariance);
    assert!(e < 0.04, "max entry error {e}");
    // planted: no division by the fit fraction, a transposed result, the sampled instead of the
    // fitted fraction on an ACS fit: each is far outside the tolerance the fit meets
    let raw: Vec<C64> = f.covariance.iter().map(|z| z * f.fit_fraction).collect();
    assert!(error(&raw) > 0.15, "{}", error(&raw));
    let t: Vec<C64> = (0..C * C)
        .map(|n| f.covariance[(n % C) * C + n / C])
        .collect();
    assert!(error(&t) > 0.15, "{}", error(&t));
}

#[test]
fn bitwise_at_any_thread_count() {
    let sup = band(64, 8, 55);
    let k = kspace(2, SHAPE, 8.0, &sup, 2);
    let one = fit(&k, 2, SHAPE, &sup, Policy::Band, 1).unwrap();
    for t in [2, 3, 7] {
        let m = fit(&k, 2, SHAPE, &sup, Policy::Band, t).unwrap();
        assert!(
            one.covariance
                .iter()
                .zip(&m.covariance)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()),
            "t={t}"
        );
    }
}

#[test]
fn the_policy_decides_a_support_with_gaps() {
    // central run [20, 43] (24 columns) plus scattered columns either side
    let mut sup = band(64, 20, 43);
    for i in [2, 5, 9, 50, 58] {
        sup[i] = true;
    }
    let k = kspace(2, SHAPE, 16.0, &sup, 3);
    let e = fit(&k, 2, SHAPE, &sup, Policy::Band, 1)
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("NonBandSupportError") && e.contains("gaps"),
        "{e}"
    );
    let f = fit(&k, 2, SHAPE, &sup, Policy::Acs, 1).unwrap();
    assert!(f.restricted && (f.fit_fraction - 24.0 / 64.0).abs() < 1e-15);
    assert!((f.sampled_fraction - 29.0 / 64.0).abs() < 1e-15);
    // the owner gives 0.0429 on this input (0.103 at amplitude 8, below the plateau)
    assert!(error(&f.covariance) < 0.06, "{}", error(&f.covariance));
    // planted: dividing the ACS fit by the sampled fraction (29/64) instead of the run's
    let wrong: Vec<C64> = f.covariance.iter().map(|z| z * (24.0 / 29.0)).collect();
    assert!(error(&wrong) > 0.06, "{}", error(&wrong));
    // an unknown policy raises rather than defaulting
    assert!(
        Policy::parse("bnad")
            .unwrap_err()
            .to_string()
            .contains("valid")
    );
}

#[test]
fn an_unconstrained_covariance_raises() {
    // one coil image repeated: every coil sees the same signal, the null spaces cannot fix Sigma
    let sup = vec![true; 64];
    let mut k = kspace(1, SHAPE, 1.0, &sup, 4);
    let (c0, rest) = k.split_at_mut(64 * 64);
    for ch in rest.as_chunks_mut::<{ 64 * 64 }>().0 {
        ch.copy_from_slice(c0);
    }
    let e = fit(&k, 1, SHAPE, &sup, Policy::Band, 1);
    assert!(
        matches!(&e, Err(Error::Runtime(m)) if m.starts_with("UnidentifiableCovarianceError")),
        "{e:?}"
    );
}

#[test]
fn refusals_name_the_input() {
    let sup = band(64, 8, 55);
    let k = kspace(1, SHAPE, 8.0, &sup, 5);
    assert!(fit(&k, 1, SHAPE, &sup[..60], Policy::Band, 1).is_err());
    assert!(fit(&k, 2, SHAPE, &sup, Policy::Band, 1).is_err());
    let none = vec![false; 64];
    let e = fit(&k, 1, SHAPE, &none, Policy::Band, 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("no phase-encode column"), "{e}");
    let mut nan = k.clone();
    nan[100].re = f32::NAN;
    assert!(fit(&nan, 1, SHAPE, &sup, Policy::Band, 1).is_err());
}
