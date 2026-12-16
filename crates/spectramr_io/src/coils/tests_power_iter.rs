//! `power_iter` against a direct float64 transcription of the owner's loop (a `k x k` window
//! summed in place, no separable pass), thread-count independence, and the refusals. The torch
//! owner itself is compared in `tests/test_csm_power_iter.py`.

use super::power_iter::{EPS, PowerIter, check, power_iter_threads, start};
use crate::kernels::fft::{Dir, fft2c_into};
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

/// The owner's loop in float64 with a direct window starting `off` rows/columns before the pixel.
fn naive(k: &[C32], shape: [usize; 4], v0: &[C32], p: PowerIter, off: usize) -> Vec<Complex<f64>> {
    let [b, c, h, w] = shape;
    let hw = h * w;
    let mut x = vec![C32::default(); k.len()];
    fft2c_into(k, &mut x, (h, w, 1), Dir::Inverse, 1).unwrap();
    let x: Vec<Complex<f64>> = x
        .iter()
        .map(|z| Complex::new(z.re as f64, z.im as f64))
        .collect();
    let mut v: Vec<Complex<f64>> = vec![Complex::default(); k.len()];
    for bi in 0..b {
        for px in 0..hw {
            for ci in 0..c {
                let z = v0[(bi * hw + px) * c + ci];
                v[(bi * c + ci) * hw + px] = Complex::new(z.re as f64, z.im as f64);
            }
        }
    }
    let ks = p.kernel_size;
    for _ in 0..p.num_iter {
        for bi in 0..b {
            let xs = &x[bi * c * hw..][..c * hw];
            let inner: Vec<Complex<f64>> = (0..hw)
                .map(|px| {
                    (0..c)
                        .map(|ci| xs[ci * hw + px].conj() * v[(bi * c + ci) * hw + px])
                        .sum()
                })
                .collect();
            for px in 0..hw {
                let (y, xx) = ((px / w) as isize, (px % w) as isize);
                let mut s = Complex::new(0.0, 0.0);
                for dy in 0..ks as isize {
                    for dx in 0..ks as isize {
                        let (yy, xq) = (y - off as isize + dy, xx - off as isize + dx);
                        if yy >= 0 && xq >= 0 && (yy as usize) < h && (xq as usize) < w {
                            s += inner[yy as usize * w + xq as usize];
                        }
                    }
                }
                s /= (ks * ks) as f64;
                let vn: Vec<Complex<f64>> = (0..c).map(|ci| xs[ci * hw + px] * s).collect();
                let nrm = vn.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt() + EPS;
                (0..c).for_each(|ci| v[(bi * c + ci) * hw + px] = vn[ci] / nrm);
            }
        }
    }
    v
}

fn run(k: &[C32], shape: [usize; 4], v0: &[C32], p: PowerIter, t: usize) -> Vec<C32> {
    let mut out = vec![C32::default(); k.len()];
    power_iter_threads(k, shape, v0, &p, &mut out, t).unwrap();
    out
}

fn max_err(a: &[C32], b: &[Complex<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (Complex::new(x.re as f64, x.im as f64) - y).norm())
        .fold(0.0, f64::max)
}

/// The tolerance against the float64 transcription: float32 rounding amplified by the
/// per-pixel phase's conditioning (the owner itself moves by ~3e-4 under a 1e-7 input change).
const TOL: f64 = 2e-3;

#[test]
fn matches_the_direct_float64_loop_for_even_and_odd_windows() {
    for (shape, ks, iters) in [
        ([2, 4, 24, 20], 6, 10),
        ([1, 3, 17, 23], 7, 10),
        ([2, 2, 16, 16], 2, 3),
        ([1, 4, 9, 12], 1, 4),
        ([1, 4, 8, 8], 11, 2),
    ] {
        let k = phantom(shape);
        let v0 = start::<f32>(0, shape).unwrap();
        let p = PowerIter {
            kernel_size: ks,
            num_iter: iters,
        };
        let got = run(&k, shape, &v0, p, 1);
        let want = naive(&k, shape, &v0, p, ks / 2);
        let e = max_err(&got, &want);
        assert!(e < TOL, "{shape:?} k={ks}: {e}");
    }
}

#[test]
fn a_mirrored_even_window_is_caught() {
    // Planted violation: the window one pixel late ((k-1)/2 before the pixel) for even k.
    let shape = [1, 4, 24, 20];
    let (k, v0) = (phantom(shape), start::<f32>(0, shape).unwrap());
    let p = PowerIter {
        kernel_size: 6,
        num_iter: 10,
    };
    let got = run(&k, shape, &v0, p, 1);
    let e = max_err(&got, &naive(&k, shape, &v0, p, 2));
    assert!(e > 30.0 * TOL, "a one-pixel window shift went unseen: {e}");
}

#[test]
fn another_seed_is_caught() {
    let shape = [1, 4, 24, 20];
    let k = phantom(shape);
    let p = PowerIter {
        kernel_size: 6,
        num_iter: 10,
    };
    let got = run(&k, shape, &start::<f32>(1, shape).unwrap(), p, 1);
    let want = naive(&k, shape, &start::<f32>(0, shape).unwrap(), p, 3);
    assert!(max_err(&got, &want) > 30.0 * TOL);
}

#[test]
fn bitwise_across_thread_counts() {
    let shape = [5, 4, 64, 48];
    let (k, v0) = (phantom(shape), start::<f32>(3, shape).unwrap());
    let p = PowerIter {
        kernel_size: 6,
        num_iter: 10,
    };
    let one = run(&k, shape, &v0, p, 1);
    for t in [2, 3, 8] {
        assert!(
            one.iter()
                .zip(run(&k, shape, &v0, p, t))
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
        );
    }
}

#[test]
fn maps_are_unit_and_parallel_to_the_coil_images() {
    // Scaled so that ||x s|| dwarfs the owner's 1e-8 floor at every pixel (below it the maps
    // shrink with the data, as the owner's do).
    let shape = [2, 4, 32, 32];
    let k: Vec<C32> = phantom(shape).iter().map(|z| z * 100.0).collect();
    let v0 = start::<f32>(0, shape).unwrap();
    let got = run(
        &k,
        shape,
        &v0,
        PowerIter {
            kernel_size: 6,
            num_iter: 10,
        },
        1,
    );
    let mut x = vec![C32::default(); k.len()];
    fft2c_into(&k, &mut x, (32, 32, 1), Dir::Inverse, 1).unwrap();
    let hw = 32 * 32;
    for bi in 0..2 {
        for px in 0..hw {
            let at = |ci: usize| (bi * 4 + ci) * hw + px;
            let n: f32 = (0..4).map(|ci| got[at(ci)].norm_sqr()).sum::<f32>().sqrt();
            let xn: f32 = (0..4).map(|ci| x[at(ci)].norm_sqr()).sum::<f32>().sqrt();
            let ip: C32 = (0..4).map(|ci| x[at(ci)].conj() * got[at(ci)]).sum();
            assert!(
                (n - 1.0).abs() < 1e-5 && (ip.norm() / xn - 1.0).abs() < 1e-4,
                "{bi} {px}"
            );
        }
    }
}

#[test]
fn no_iterations_return_the_start() {
    let shape = [2, 3, 5, 4];
    let v0 = start::<f32>(0, shape).unwrap();
    let got = run(
        &phantom(shape),
        shape,
        &v0,
        PowerIter {
            kernel_size: 6,
            num_iter: 0,
        },
        1,
    );
    assert_eq!(got[(3 + 2) * 20 + 7], v0[(20 + 7) * 3 + 2]);
}

#[test]
fn the_start_is_the_normalised_draw() {
    use crate::rng::torch_normal::TorchRandn;
    let shape = [1, 4, 3, 3];
    let v0 = start::<f64>(0, shape).unwrap();
    let d = f64::randn_complex(0, 36).unwrap();
    let n = (0..8).map(|i| d[i] * d[i]).sum::<f64>().sqrt() + EPS;
    assert_eq!(v0[1], Complex::new(d[2] / n, d[3] / n));
}

#[test]
fn complex128_runs_and_tracks_complex64() {
    let shape = [1, 4, 20, 18];
    let k = phantom(shape);
    let k64: Vec<Complex<f64>> = k
        .iter()
        .map(|z| Complex::new(z.re as f64, z.im as f64))
        .collect();
    let p = PowerIter {
        kernel_size: 6,
        num_iter: 10,
    };
    // complex128 draws its own start (as torch does), so both precisions take the float32 one.
    let v0 = start::<f32>(0, shape).unwrap();
    let v64: Vec<Complex<f64>> = v0
        .iter()
        .map(|z| Complex::new(z.re as f64, z.im as f64))
        .collect();
    let mut out = vec![Complex::<f64>::default(); k.len()];
    power_iter_threads(&k64, shape, &v64, &p, &mut out, 2).unwrap();
    let got32 = run(&k, shape, &v0, p, 1);
    assert!(max_err(&got32, &out) < TOL);
}

#[test]
fn refusals() {
    let p = PowerIter {
        kernel_size: 6,
        num_iter: 10,
    };
    assert!(check([1, 0, 4, 4], &p).is_err());
    assert!(
        check(
            [1, 4, 4, 4],
            &PowerIter {
                kernel_size: 0,
                num_iter: 1
            }
        )
        .is_err()
    );
    assert!(check([usize::MAX, 4, 4, 4], &p).is_err());
    let shape = [1, 4, 4, 4];
    let (k, v0) = (phantom(shape), start::<f32>(0, shape).unwrap());
    let mut short = vec![C32::default(); 63];
    assert!(power_iter_threads(&k, shape, &v0, &p, &mut short, 1).is_err());
    assert!(
        power_iter_threads(&k, shape, &v0[..63], &p, &mut vec![C32::default(); 64], 1).is_err()
    );
    assert!(start::<f32>(0, [1, 1, 1, 7]).is_err());
}
