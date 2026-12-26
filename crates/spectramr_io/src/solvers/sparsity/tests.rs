//! The frames against sums over pixels, their adjoints and bounds, and the lane's copies.

use super::filters::{Bands, shearlet_count, shearlets, undecimated};
use super::frame::Frame;
use super::{Ops, Patches};
use crate::kernels::linalg::C64;
use crate::kernels::wavelet::{analysis_low, names};
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::reg::Split;
use crate::solvers::space::{C32, Grid, Space};
use crate::solvers::space_cpu::CpuSpace;
use crate::solvers::splitting::terms::Term;
use crate::solvers::tests::{draw, inner, norm, off, wide};
use std::f64::consts::TAU;

const PLANE: (usize, usize) = (24, 20);

fn frame<'a>(s: &CpuSpace<'a>, items: usize, bands: Bands, coarse: bool) -> Frame<CpuSpace<'a>> {
    let grid = Grid {
        items,
        frames: 1,
        h: PLANE.0,
        w: PLANE.1,
    };
    let lam = s.scalars(1.0).unwrap();
    Frame::new(s, lam, grid, bands, coarse).unwrap()
}

/// The filter of a band: its inverse DFT, pixel `(0, 0)` first.
fn impulse(b: &Bands, band: usize) -> Vec<C64> {
    let (h, w) = b.plane;
    let m = &b.m[band * h * w..][..h * w];
    let turn = |k: usize, x: usize, n: usize| {
        let k = k as f64 - (n / 2) as f64;
        TAU * k * x as f64 / n as f64
    };
    (0..h * w)
        .map(|r| {
            let at = |e: usize| turn(e / w, r / w, h) + turn(e % w, r % w, w);
            let sum: C64 = (0..h * w).map(|e| m[e] * C64::cis(at(e))).sum();
            sum / (h * w) as f64
        })
        .collect()
}

#[test]
fn the_undecimated_wavelet_is_a_parseval_frame_and_the_shearlets_a_bounded_one() {
    for name in names() {
        for levels in 1..=4 {
            let b = undecimated(name, levels, PLANE).unwrap();
            assert_eq!(b.count(), 1 + 3 * levels);
            assert!(b.power().iter().all(|p| (p - 1.0).abs() < 1e-12), "{name}");
            let b = shearlets(name, levels, PLANE).unwrap();
            assert_eq!(b.count(), shearlet_count(levels));
            let p = b.power();
            let low = p.iter().copied().fold(f64::INFINITY, f64::min);
            let high = p.iter().copied().fold(0.0, f64::max);
            assert!(low > 0.4 && high < 4.0, "{name} {levels}: {low} {high}");
        }
    }
}

/// Every band is real in the image, and the shear follows its slope: row `y` of the filter of
/// shear `k` lies `k / 2` pixels along `w` from the one before, by the centroid of its energy.
#[test]
fn a_shearlet_is_real_and_leans_with_its_shear() {
    let b = shearlets("db2", 1, PLANE).unwrap();
    let (h, w) = PLANE;
    let signed = |i: usize, n: usize| i as f64 - if 2 * i > n { n as f64 } else { 0.0 };
    for (band, shear) in (1..=5).zip(-2i32..=2) {
        let f = impulse(&b, band);
        assert!(f.iter().all(|z| z.im.abs() < 1e-12));
        // (weight, row, centroid) of every row that holds something.
        let rows: Vec<(f64, f64, f64)> = (0..h)
            .map(|y| {
                let row = &f[y * w..][..w];
                let size: f64 = row.iter().map(|z| z.norm_sqr()).sum();
                let first = row
                    .iter()
                    .enumerate()
                    .map(|(x, z)| signed(x, w) * z.norm_sqr());
                (size, signed(y, h), first.sum::<f64>() / size)
            })
            .filter(|r| r.0 > 1e-6)
            .collect();
        let mean = |of: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
            let all: f64 = rows.iter().map(|r| r.0).sum();
            rows.iter().map(|r| r.0 * of(r)).sum::<f64>() / all
        };
        let (y, x) = (mean(&|r| r.1), mean(&|r| r.2));
        let slope = mean(&|r| (r.1 - y) * (r.2 - x)) / mean(&|r| (r.1 - y).powi(2));
        assert!(
            (slope - f64::from(shear) / 2.0).abs() < 0.1,
            "{shear}: {slope}"
        );
    }
}

/// The decimated bands of the repo's transform are the samples of ours: level 1, along both axes.
#[test]
fn the_first_level_holds_the_decimated_coefficients() {
    let (h, w) = PLANE;
    let x: Vec<C64> = draw(3, h * w).iter().map(wide).collect();
    for name in names() {
        let dec = analysis_low(name).unwrap();
        let n = dec.len();
        let filters: [Vec<f64>; 2] = [
            dec.iter().rev().copied().collect(),
            (0..n)
                .map(|t| if t % 2 == 0 { dec[t] } else { -dec[t] })
                .collect(),
        ];
        let b = undecimated(name, 1, PLANE).unwrap();
        for (band, (along_h, along_w)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
            let f = impulse(&b, band);
            for (r, q) in [(0, 0), (3, 7), (23, 19), (11, 1)] {
                let mut direct = C64::default();
                for (t, a) in filters[along_h].iter().enumerate() {
                    for (v, c) in filters[along_w].iter().enumerate() {
                        let y = (r + t + 1 + h - n / 2) % h;
                        let z = (q + v + 1 + w - n / 2) % w;
                        direct += x[y * w + z] * (a * c / 2.0);
                    }
                }
                let ours: C64 = (0..h * w)
                    .map(|e| f[(r + h - e / w) % h * w + (q + w - e % w) % w] * x[e])
                    .sum();
                assert!((ours - direct).norm() < 1e-12, "{name} {band} {r} {q}");
            }
        }
    }
}

#[test]
fn a_frame_has_an_exact_adjoint_a_known_norm_and_one_convolution_as_normal() {
    let (items, n) = (2, PLANE.0 * PLANE.1);
    let s = CpuSpace::new(items, 2);
    for coarse in [false, true] {
        for bands in [undecimated("db4", 2, PLANE), shearlets("haar", 3, PLANE)] {
            let mut k = frame(&s, items, bands.unwrap(), coarse);
            let len = k.dual_len();
            let (x, u) = (draw(1, items * n), draw(2, items * len));
            let load = |v: &[C32]| {
                let mut o = s.vector(v.len() / items).unwrap();
                s.store(v, &mut o).unwrap();
                o
            };
            let (xv, uv) = (load(&x), load(&u));
            let (mut kx, mut ku) = (s.vector(len).unwrap(), s.vector(n).unwrap());
            k.analyse(&s, &xv, &mut kx).unwrap();
            k.synthesise(&s, &uv, &mut ku).unwrap();
            let (a, b) = (inner(kx.get(), &u), inner(&x, ku.get()));
            assert!((a - b).norm() < 1e-6 * norm(&x) * norm(&u), "{a} {b}");
            assert!(norm(kx.get()) <= norm(&x) * (1.0 + 1e-6));
            // K^H K by the two passes and by the one filter.
            k.synthesise(&s, &kx, &mut ku).unwrap();
            let (mut wide, mut image) = (s.vector(len).unwrap(), s.vector(n).unwrap());
            let mut normal = s.vector(n).unwrap();
            let one = s.scalars(1.0).unwrap();
            k.add_normal(&s, &one, &xv, (&mut wide, &mut image), &mut normal)
                .unwrap();
            assert!(off(normal.get(), ku.get()) < 1e-6);
        }
    }
}

/// The norm is attained: `sum |m|^2` peaks at 1.
#[test]
fn the_weighted_bands_have_norm_one() {
    for coarse in [false, true] {
        for b in [undecimated("db2", 3, PLANE), shearlets("db2", 3, PLANE)] {
            let (b, factor) = b.unwrap().weighted(coarse);
            let top = b.power().into_iter().fold(0.0, f64::max);
            assert!((top - 1.0).abs() < 1e-12 && factor > 0.0);
        }
    }
}

const G: Patches = Patches {
    plane: (7, 9),
    side: 3,
    atoms: 9,
};

#[test]
fn patches_wrap_and_their_overlap_is_the_scaled_adjoint_and_the_inverse() {
    let (items, n, m) = (2, G.count(), G.pixels());
    let s = CpuSpace::new(items, 3);
    let (x, u) = (draw(1, items * n), draw(2, items * n * m));
    let (mut xv, mut uv) = (s.vector(n).unwrap(), s.vector(n * m).unwrap());
    s.store(&x, &mut xv).unwrap();
    s.store(&u, &mut uv).unwrap();
    let (mut y, mut back) = (s.vector(n * m).unwrap(), s.vector(n).unwrap());
    s.patches(&G, &xv, &mut y).unwrap();
    for (i, p, r, q) in [(0, 0, 0, 0), (1, 5, 6, 8), (0, 7, 5, 8), (1, 8, 6, 7)] {
        let from = (r + p / 3) % 7 * 9 + (q + p % 3) % 9;
        assert_eq!(y.get()[(i * m + p) * n + r * 9 + q], x[i * n + from]);
    }
    s.overlap(&G, &uv, &mut back).unwrap();
    let (a, b) = (inner(y.get(), &u), inner(&x, back.get()) * m as f64);
    assert!((a - b).norm() < 1e-5 * a.norm());
    s.overlap(&G, &y, &mut back).unwrap();
    assert!(off(back.get(), &x) < 1e-7);
}
