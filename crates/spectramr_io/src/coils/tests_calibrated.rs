//! `calibrated` against the owner's three steps written out (the window as `confine_to_acs` states
//! it, the decompression over the whole grid, then `unit_coil_rss`), and planted departures: the
//! other band placement, no decompression, no normalisation. The torch owner itself is compared in
//! `tests/test_csm_power_iter.py`.

use super::calibrated::{Calibrated, LOG_CEILING, LOG_EPS, Method, calibrated_threads};
use super::combine::unit_coil_rss_threads;
use super::power_iter::{power_iter_threads, start};
use super::tests_power_iter::phantom;
use crate::kernels::norm::map::log_rescale;
use crate::transforms::project::normalize::{pairs_of, pairs_of_mut};
use num_complex::Complex;

type C32 = Complex<f32>;

fn cal(acs: (usize, usize), log_scaled: bool) -> Calibrated {
    Calibrated {
        method: Method::PowerIter,
        acs,
        log_scaled,
        kernel_size: 5,
        eigen_threshold: 0.95,
        eps: 1e-8,
    }
}

/// `log1p` of the magnitude, the compression `decompress_kspace_log` undoes.
fn compress(k: &[C32]) -> Vec<C32> {
    let mut out = vec![C32::default(); k.len()];
    log_rescale(pairs_of(k), pairs_of_mut(&mut out), 0, 0, LOG_EPS, None, 1).unwrap();
    out
}

/// The owner's order: decompress all of `k`, zero outside `[h0, h0 + a)` with `h0 = n//2 - a//2`
/// (or `start(n, a)` when planted), estimate, normalise.
fn owner_order(
    k: &[C32],
    shape: [usize; 4],
    c: &Calibrated,
    band: fn(usize, usize) -> usize,
    rss: bool,
) -> Vec<C32> {
    let [b, ch, h, w] = shape;
    let mut lin = k.to_vec();
    if c.log_scaled {
        log_rescale(
            pairs_of(k),
            pairs_of_mut(&mut lin),
            0,
            0,
            LOG_EPS,
            Some(LOG_CEILING),
            1,
        )
        .unwrap();
    }
    let (ah, aw) = (c.acs.0.min(h), c.acs.1.min(w));
    let (h0, w0) = (band(h, ah), band(w, aw));
    for (i, z) in lin.iter_mut().enumerate() {
        let (y, x) = ((i / w) % h, i % w);
        if !(h0..h0 + ah).contains(&y) || !(w0..w0 + aw).contains(&x) {
            *z = C32::default();
        }
    }
    let v0 = start::<f32>(0, shape).unwrap();
    let mut maps = vec![C32::default(); k.len()];
    power_iter_threads(&lin, shape, &v0, &c.power_iter(), &mut maps, 1).unwrap();
    if !rss {
        return maps;
    }
    let mut out = vec![C32::default(); k.len()];
    unit_coil_rss_threads(&maps, (b, ch, h * w), c.eps as f32, &mut out, 1).unwrap();
    out
}

fn on_dc(n: usize, a: usize) -> usize {
    n / 2 - a / 2
}

fn from_edge(n: usize, a: usize) -> usize {
    (n - a) / 2
}

fn run(k: &[C32], shape: [usize; 4], c: &Calibrated, threads: usize) -> Vec<C32> {
    let v0 = start::<f32>(0, shape).unwrap();
    let mut out = vec![C32::default(); k.len()];
    calibrated_threads(k, shape, &v0, c, &mut out, threads).unwrap();
    out
}

fn same(a: &[C32], b: &[C32]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

#[test]
fn bitwise_the_owner_order_odd_and_even_grids() {
    for (shape, acs) in [
        ([2, 4, 20, 18], (7, 7)),
        ([1, 3, 21, 16], (6, 9)),
        ([1, 2, 12, 12], (40, 40)),
    ] {
        let k = phantom(shape);
        for log_scaled in [false, true] {
            let k = if log_scaled { compress(&k) } else { k.clone() };
            let c = cal(acs, log_scaled);
            assert!(
                same(
                    &run(&k, shape, &c, 1),
                    &owner_order(&k, shape, &c, on_dc, true)
                ),
                "{shape:?} {acs:?} {log_scaled}"
            );
        }
    }
}

#[test]
fn unit_coil_rss_and_thread_independent() {
    let shape = [2, 4, 24, 20];
    let k: Vec<C32> = phantom(shape).iter().map(|z| z * 100.0).collect();
    let c = cal((8, 8), false);
    let one = run(&k, shape, &c, 1);
    assert!(same(&one, &run(&k, shape, &c, 5)));
    let hw = 24 * 20;
    for bi in 0..2 {
        for px in 0..hw {
            let s: f32 = (0..4)
                .map(|ci| one[(bi * 4 + ci) * hw + px].norm_sqr())
                .sum();
            assert!((s - 1.0).abs() < 1e-5, "rss {s}");
        }
    }
}

#[test]
fn planted_departures_differ() {
    // even n, odd a: n//2 - a//2 = 5 against (n - a)//2 = 4
    let shape = [1, 3, 10, 10];
    let k = compress(&phantom(shape));
    let c = cal((3, 3), true);
    let got = run(&k, shape, &c, 1);
    assert!(
        !same(&got, &owner_order(&k, shape, &c, from_edge, true)),
        "band placement"
    );
    assert!(
        !same(
            &got,
            &owner_order(&k, shape, &cal((3, 3), false), on_dc, true)
        ),
        "decompression"
    );
    assert!(
        !same(&got, &owner_order(&k, shape, &c, on_dc, false)),
        "normalisation"
    );
}

#[test]
fn refusals() {
    let shape = [1, 2, 8, 8];
    let k = phantom(shape);
    let v0 = start::<f32>(0, shape).unwrap();
    let mut out = vec![C32::default(); k.len()];
    for bad in [
        cal((0, 4), false),
        Calibrated {
            eps: -1.0,
            ..cal((4, 4), false)
        },
        Calibrated {
            eps: f64::NAN,
            ..cal((4, 4), false)
        },
    ] {
        assert!(
            calibrated_threads(&k, shape, &v0, &bad, &mut out, 1).is_err(),
            "{bad:?}"
        );
    }
    assert!(calibrated_threads(&k[1..], shape, &v0, &cal((4, 4), false), &mut out, 1).is_err());
}
