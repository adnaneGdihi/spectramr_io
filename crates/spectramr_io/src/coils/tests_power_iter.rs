//! `power_iter` against the local covariance written out in float64 (a direct `k x k` window, no
//! separable pass): its power steps and its exact largest eigenvector. Known sensitivities are the
//! truth of `tests/test_csm_power_iter.py`.

use super::power_iter::{PowerIter, Slice, check, power_iter_threads};
use crate::kernels::fft::{Dir, fft2c_into};
use crate::kernels::linalg::{C64, Eigh};
use num_complex::Complex;

type C32 = Complex<f32>;

/// Smooth coil images of a smooth object, as k-space `(B, C, H, W)`.
pub(super) fn phantom([b, c, h, w]: [usize; 4]) -> Vec<C32> {
    let mut img = Vec::with_capacity(b * c * h * w);
    for bi in 0..b {
        for ci in 0..c {
            let a = 1.7 * ci as f32 + 0.1 * bi as f32;
            for y in 0..h {
                for x in 0..w {
                    let (fy, fx) = (y as f32 / h as f32 - 0.5, x as f32 / w as f32 - 0.5);
                    let obj = (1.2 - 6.0 * (fy * fy + fx * fx)).max(0.05)
                        * (1.0 + 0.3 * (9.0 * fx).sin());
                    let (dy, dx) = (fy - 0.35 * a.cos(), fx - 0.35 * a.sin());
                    let sens = (-4.0 * (dy * dy + dx * dx)).exp();
                    let ph = a + fx + 0.01 * ((x * 7 + y * 13) % 11) as f32;
                    img.push(Complex::from_polar(sens * obj, ph));
                }
            }
        }
    }
    let mut k = vec![C32::default(); img.len()];
    fft2c_into(&img, &mut k, (h, w, 1), Dir::Forward, 1).unwrap();
    k
}

fn iter(kernel_size: usize, num_iter: usize) -> PowerIter {
    PowerIter {
        kernel_size,
        num_iter,
    }
}

fn run(k: &[C32], shape: [usize; 4], p: PowerIter, t: usize) -> Vec<C32> {
    let mut out = vec![C32::default(); k.len()];
    power_iter_threads(k, shape, &p, &mut out, t).unwrap();
    out
}

/// The coil images `(B, C, H, W)` in float64.
fn images(k: &[C32], [_, _, h, w]: [usize; 4]) -> Vec<C64> {
    let mut x = vec![C32::default(); k.len()];
    fft2c_into(k, &mut x, (h, w, 1), Dir::Inverse, 1).unwrap();
    x.iter()
        .map(|z| C64::new(z.re as f64, z.im as f64))
        .collect()
}

/// `sum x x^H` of slice `bi` over the `ks x ks` window that starts `off` before pixel `px`.
fn covariance(
    x: &[C64],
    [_, c, h, w]: [usize; 4],
    (bi, px): (usize, usize),
    (ks, off): (usize, usize),
) -> Vec<C64> {
    let mut r = vec![C64::default(); c * c];
    let side = |at: usize, n: usize| (at.max(off) - off)..n.min((at + ks).max(off) - off);
    for y in side(px / w, h) {
        for q in side(px % w, w) {
            let v = |i: usize| x[((bi * c + i) * h + y) * w + q];
            for i in 0..c {
                (0..c).for_each(|j| r[i * c + j] += v(i) * v(j).conj());
            }
        }
    }
    r
}

/// The largest `sin` of the angle between the maps and the exact eigenvectors of the windows.
fn against_exact(got: &[C32], k: &[C32], shape: [usize; 4], win: (usize, usize)) -> f64 {
    let ([b, c, h, w], x) = (shape, images(k, shape));
    let (mut e, mut top) = (Eigh::new(c), vec![C64::default(); c]);
    let mut worst = 0f64;
    for at in (0..b).flat_map(|bi| (0..h * w).map(move |px| (bi, px))) {
        e.top(&covariance(&x, shape, at, win), &mut top).unwrap();
        let dot: C64 = (0..c)
            .map(|i| {
                let z = got[(at.0 * c + i) * h * w + at.1];
                top[i].conj() * C64::new(z.re as f64, z.im as f64)
            })
            .sum();
        worst = worst.max((1.0 - dot.norm_sqr().min(1.0)).sqrt());
    }
    worst
}

/// `iters` power steps on the direct covariance from the slice's reference, phase taken off.
fn by_hand(k: &[C32], shape: [usize; 4], p: PowerIter) -> Vec<C64> {
    let ([b, c, h, w], x) = (shape, images(k, shape));
    let mut out = vec![C64::default(); k.len()];
    for bi in 0..b {
        let whole = covariance(&x, shape, (bi, 0), (2 * (h + w), h + w));
        let r = Slice::of(&whole, c).reference;
        for px in 0..h * w {
            let m = covariance(&x, shape, (bi, px), (p.kernel_size, p.kernel_size / 2));
            let mut v = r.clone();
            for _ in 0..p.num_iter {
                let u: Vec<C64> = m
                    .chunks_exact(c)
                    .map(|row| row.iter().zip(&v).map(|(a, z)| a * z).sum())
                    .collect();
                let n = u.iter().map(C64::norm_sqr).sum::<f64>().sqrt();
                v = u.iter().map(|z| z / n).collect();
            }
            let dot: C64 = r.iter().zip(&v).map(|(a, z)| a.conj() * z).sum();
            (0..c).for_each(|i| {
                out[(bi * c + i) * h * w + px] = v[i] * dot.conj() / dot.norm();
            });
        }
    }
    out
}

fn max_err(a: &[C32], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (C64::new(x.re as f64, x.im as f64) - y).norm())
        .fold(0.0, f64::max)
}

fn same(a: &[C32], b: &[C32]) -> bool {
    let bits = |z: &C32| (z.re.to_bits(), z.im.to_bits());
    a.iter().zip(b).all(|(x, y)| bits(x) == bits(y))
}

const TOL: f64 = 1e-4;

#[test]
fn the_steps_are_those_of_the_direct_covariance() {
    for (shape, ks, iters) in [
        ([2, 4, 24, 20], 6, 10),
        ([1, 3, 17, 23], 7, 2),
        ([1, 2, 40, 9], 12, 1), // two bands
        ([1, 4, 9, 12], 1, 4),
        ([1, 4, 8, 8], 11, 3),
    ] {
        let (k, p) = (phantom(shape), iter(ks, iters));
        let e = max_err(&run(&k, shape, p, 1), &by_hand(&k, shape, p));
        assert!(e < TOL, "{shape:?} k={ks}: {e}");
    }
}

#[test]
fn many_steps_reach_the_largest_eigenvector() {
    for (shape, ks) in [([2, 4, 20, 18], 6), ([1, 5, 15, 21], 5)] {
        let k = phantom(shape);
        let off = against_exact(&run(&k, shape, iter(ks, 60), 1), &k, shape, (ks, ks / 2));
        let one = against_exact(&run(&k, shape, iter(ks, 1), 1), &k, shape, (ks, ks / 2));
        assert!(
            off < 2e-3 && one > 3.0 * off,
            "{shape:?}: {off} after one {one}"
        );
        // planted: the even window one pixel late, and another window
        if ks % 2 == 0 {
            let late = against_exact(
                &run(&k, shape, iter(ks, 60), 1),
                &k,
                shape,
                (ks, ks / 2 - 1),
            );
            assert!(
                late > 5.0 * off.max(1e-3),
                "a shifted window went unseen: {late}"
            );
        }
        let narrow = against_exact(&run(&k, shape, iter(1, 60), 1), &k, shape, (ks, ks / 2));
        assert!(
            narrow > 5.0 * off.max(1e-3),
            "kernel_size had no effect: {narrow}"
        );
    }
}

#[test]
fn bitwise_across_thread_counts() {
    let shape = [5, 4, 70, 48];
    let k = phantom(shape);
    let one = run(&k, shape, iter(6, 10), 1);
    for t in [2, 3, 8] {
        assert!(same(&one, &run(&k, shape, iter(6, 10), t)));
    }
}

#[test]
fn the_scale_of_the_data_does_not_matter() {
    let shape = [1, 4, 24, 20];
    let k = phantom(shape);
    let want = run(&k, shape, iter(5, 4), 1);
    for s in [2f32.powi(-50), 2f32.powi(40)] {
        let ks: Vec<C32> = k.iter().map(|z| z * s).collect();
        assert!(same(&want, &run(&ks, shape, iter(5, 4), 1)), "{s}");
    }
}

#[test]
fn no_signal_is_zero_and_a_bad_slice_stays_alone() {
    let shape = [3, 2, 16, 16];
    let mut k = phantom(shape);
    let slab = 2 * 256;
    k[..slab].fill(C32::default());
    k[slab + 7] = C32::new(f32::NAN, 0.0);
    let got = run(&k, shape, iter(5, 3), 2);
    assert!(got[..slab].iter().all(|z| *z == C32::default()));
    assert!(
        got[slab..2 * slab]
            .iter()
            .all(|z| z.re.is_nan() && z.im.is_nan())
    );
    for px in 0..256 {
        let n = got[2 * slab + px].norm_sqr() + got[2 * slab + 256 + px].norm_sqr();
        assert!((n - 1.0).abs() < 1e-5);
    }
}

#[test]
fn a_part_that_the_reference_does_not_see_has_its_own_coil() {
    // Coil 0 sees the upper half, the weaker coil 1 the lower: the reference is coil 0 alone.
    let (h, w) = (32, 16);
    let mut img = vec![C32::default(); 2 * h * w];
    img[..h / 2 * w].fill(C32::new(1.0, 0.0));
    img[h * w + h / 2 * w..].fill(C32::new(0.0, 0.3));
    let mut k = vec![C32::default(); img.len()];
    fft2c_into(&img, &mut k, (h, w, 1), Dir::Forward, 1).unwrap();
    let got = run(&k, [1, 2, h, w], iter(3, 10), 1);
    for px in 0..h * w {
        let (own, other) = (got[(px / w >= h / 2) as usize * h * w + px], px / w);
        if other < h / 2 - 2 || other > h / 2 + 2 {
            assert!((own.norm() - 1.0).abs() < 1e-3, "row {other}: {own}");
        }
    }
}

#[test]
fn the_reference_of_a_slice() {
    let c = |re: f64, im: f64| C64::new(re, im);
    // v v^H + 0.1 with v = (0, 3, 4i) / 5: coil 0 is silent, coil 1 holds over half of the most
    let g = [
        c(0.1, 0.0),
        c(0.0, 0.0),
        c(0.0, 0.0),
        c(0.0, 0.0),
        c(0.46, 0.0),
        c(0.0, -0.48),
        c(0.0, 0.0),
        c(0.0, 0.48),
        c(0.74, 0.0),
    ];
    let s = Slice::of(&g, 3);
    let want = [c(0.0, 0.0), c(0.6, 0.0), c(0.0, 0.8)];
    assert!(
        s.reference
            .iter()
            .zip(want)
            .all(|(a, b)| (a - b).norm() < 1e-12)
    );
    assert_eq!(s.scale, 1.0); // trace 1.3
    assert_eq!(Slice::of(&g.map(|z| z * 64.0), 3).scale, 0.125);
    // equal eigenvalues: the start itself, whatever the rounding of the entries
    let one = [c(1.0, 0.0), c(1e-17, 0.0), c(1e-17, 0.0), c(1.0, 0.0)];
    assert!((Slice::of(&one, 2).reference[0] - 1.0).norm() < 1e-12);
    assert_eq!(Slice::of(&[C64::default(); 4], 2).scale, 1.0);
}

#[test]
fn complex128_tracks_complex64() {
    let shape = [1, 4, 20, 18];
    let k = phantom(shape);
    let wide: Vec<C64> = k
        .iter()
        .map(|z| C64::new(z.re as f64, z.im as f64))
        .collect();
    let mut out = vec![C64::default(); k.len()];
    power_iter_threads(&wide, shape, &iter(6, 10), &mut out, 2).unwrap();
    assert!(max_err(&run(&k, shape, iter(6, 10), 1), &out) < TOL);
}

#[test]
fn refusals() {
    assert!(check([1, 0, 4, 4], &iter(6, 10)).is_err());
    assert!(check([1, 4, 4, 4], &iter(0, 1)).is_err());
    assert!(check([1, 4, 4, 4], &iter(3, 0)).is_err());
    assert!(check([usize::MAX, 4, 4, 4], &iter(6, 10)).is_err());
    let shape = [1, 4, 4, 4];
    let mut short = vec![C32::default(); 63];
    assert!(power_iter_threads(&phantom(shape), shape, &iter(3, 2), &mut short, 1).is_err());
}
