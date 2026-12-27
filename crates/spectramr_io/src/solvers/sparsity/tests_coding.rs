//! The pursuit against exhaustive least squares and the dictionary's update against its normal
//! equations.

use super::Patches;
use super::coding::{Dictionary, cosines};
use crate::solvers::Backend;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::space::{C32, Space, num};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use crate::solvers::tests::{C64, draw, norm, wide};

const G: Patches = Patches {
    plane: (16, 12),
    side: 3,
    atoms: 16,
};

fn load<'a>(s: &CpuSpace<'a>, v: &[C32]) -> CpuVector<'a> {
    let mut o = s.vector(v.len() / s.items()).unwrap();
    s.store(v, &mut o).unwrap();
    o
}

#[test]
fn the_cosines_are_unit_and_orthonormal_when_square() {
    for (side, atoms) in [(4, 16), (6, 36), (4, 49)] {
        let d = cosines(side, atoms);
        let dot = |a: usize, b: usize| -> f64 {
            (0..side * side)
                .map(|p| d[p * atoms + a] * d[p * atoms + b])
                .sum()
        };
        for a in 0..atoms {
            assert!((dot(a, a) - 1.0).abs() < 1e-12);
            if atoms == side * side {
                assert!((0..a).all(|b| dot(a, b).abs() < 1e-12));
            }
        }
    }
}

/// `min ||y - D_S a||^2` by Gram-Schmidt on the atoms of `S`.
fn residual(d: &[C64], y: &[C64], atoms: &[usize]) -> (Vec<C64>, f64) {
    let (m, mut r) = (y.len(), y.to_vec());
    let mut basis: Vec<Vec<C64>> = vec![];
    for &a in atoms {
        let mut q: Vec<C64> = (0..m).map(|p| d[p * G.atoms + a]).collect();
        for _ in 0..2 {
            for b in &basis {
                let c: C64 = b.iter().zip(&q).map(|(b, q)| b.conj() * q).sum();
                q.iter_mut().zip(b).for_each(|(q, b)| *q -= b * c);
            }
        }
        let size = q.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        q.iter_mut().for_each(|z| *z /= size);
        let c: C64 = q.iter().zip(&r).map(|(q, r)| q.conj() * r).sum();
        r.iter_mut().zip(&q).for_each(|(r, q)| *r -= q * c);
        basis.push(q);
    }
    let left = r.iter().map(|z| z.norm_sqr()).sum();
    (r, left)
}

#[test]
fn the_pursuit_takes_the_best_atom_each_time_and_fits_all_of_them() {
    let (n, m, k) = (G.count(), G.pixels(), G.atoms);
    let s = CpuSpace::new(1, 2);
    let y = draw(7, n * m);
    let yv = load(&s, &y);
    let mut dict = Dictionary::new(&s, G).unwrap();
    let floor = s.scalars(0.0).unwrap();
    for sparsity in 1..=5 {
        dict.code(&s, &yv, (sparsity, &floor)).unwrap();
        let d: Vec<C64> = dict.atoms.get().iter().map(wide).collect();
        let mut coded = s.vector(n * m).unwrap();
        dict.decode(&s, &mut coded).unwrap();
        for r in (0..n).step_by(5) {
            let patch: Vec<C64> = (0..m).map(|p| wide(&y[p * n + r])).collect();
            let mut picked: Vec<usize> = vec![];
            for _ in 0..sparsity {
                let (left, _) = residual(&d, &patch, &picked);
                let fit = |a: usize| -> f64 {
                    let c: C64 = (0..m).map(|p| d[p * k + a].conj() * left[p]).sum();
                    c.norm_sqr()
                };
                let free = (0..k).filter(|a| !picked.contains(a));
                picked.push(free.max_by(|&a, &b| fit(a).total_cmp(&fit(b))).unwrap());
            }
            let used: Vec<usize> = (0..k)
                .filter(|a| dict.codes.get()[a * n + r] != C32::default())
                .collect();
            let (_, want) = residual(&d, &patch, &picked);
            picked.sort_unstable();
            assert_eq!(used, picked);
            let got: f64 = (0..m)
                .map(|p| (wide(&coded.get()[p * n + r]) - patch[p]).norm_sqr())
                .sum();
            assert!((got - want).abs() < 1e-5 * (1.0 + want), "{got} {want}");
        }
    }
}

#[test]
fn a_patch_within_the_floor_takes_no_more_atoms() {
    let s = CpuSpace::new(1, 1);
    let (n, m) = (G.count(), G.pixels());
    let yv = load(&s, &draw(8, n * m));
    let mut dict = Dictionary::new(&s, G).unwrap();
    let mut coded = s.vector(n * m).unwrap();
    let floor = s.scalars(3.0).unwrap();
    dict.code(&s, &yv, (9, &floor)).unwrap();
    dict.decode(&s, &mut coded).unwrap();
    s.axpby(num(-1.0), &yv, num(1.0), &mut coded).unwrap();
    for r in 0..n {
        let left: f64 = (0..m)
            .map(|p| wide(&coded.get()[p * n + r]).norm_sqr())
            .sum();
        assert!(left <= 3.0 + 1e-4);
        let count = (0..G.atoms)
            .filter(|a| dict.codes.get()[a * n + r] != C32::default())
            .count();
        assert!(count < 9);
    }
}

/// `D = Y A^H (A A^H)^-1` minimises the misfit of the codes: the gradient vanishes, the fit
/// improves, every atom has unit norm and one that no patch uses is the one before.
#[test]
fn the_update_is_the_least_squares_dictionary_and_keeps_unused_atoms() {
    let (items, n, m, k) = (2, G.count(), G.pixels(), G.atoms);
    let s = CpuSpace::new(items, 2);
    let y = draw(9, items * n * m);
    let yv = load(&s, &y);
    let mut dict = Dictionary::new(&s, G).unwrap();
    let floor = s.scalars(0.0).unwrap();
    dict.code(&s, &yv, (3, &floor)).unwrap();
    let mut codes = dict.codes.get().to_vec();
    codes[4 * n..5 * n].fill(C32::default());
    s.store(&codes, &mut dict.codes).unwrap();
    let before = dict.atoms.get().to_vec();
    dict.learn(&s, &yv).unwrap();
    let after = dict.atoms.get().to_vec();
    for i in 0..items {
        let (y, a) = (&y[i * n * m..][..n * m], &codes[i * n * k..][..n * k]);
        let d = &after[i * m * k..][..m * k];
        for j in 0..k {
            let column: Vec<C32> = (0..m).map(|p| d[p * k + j]).collect();
            assert!((norm(&column) - 1.0).abs() < 1e-6);
            if (i, j) == (0, 4) {
                (0..m).for_each(|p| assert_eq!(d[p * k + j], before[p * k + j]));
            }
        }
        // The columns of the least-squares dictionary are those of `d` times a scale each: fit the
        // scales, then the gradient of the misfit is 0.
        let ahead = |p: usize, r: usize, t: &[C64]| -> C64 {
            (0..k)
                .map(|j| wide(&d[p * k + j]) * t[j] * wide(&a[j * n + r]))
                .sum()
        };
        let mut t = vec![C64::new(1.0, 0.0); k];
        for _ in 0..400 {
            for j in 0..k {
                let (mut top, mut low) = (C64::default(), 0.0);
                for r in (0..n).filter(|r| a[j * n + r] != C32::default()) {
                    for p in 0..m {
                        let v = wide(&d[p * k + j]) * wide(&a[j * n + r]);
                        top += v.conj() * (wide(&y[p * n + r]) - ahead(p, r, &t));
                        low += v.norm_sqr();
                    }
                }
                if low > 0.0 {
                    t[j] += top / low;
                }
            }
        }
        for j in 0..k {
            for p in 0..m {
                let slope: C64 = (0..n)
                    .map(|r| (wide(&y[p * n + r]) - ahead(p, r, &t)) * wide(&a[j * n + r]).conj())
                    .sum();
                assert!(slope.norm() < 1e-3, "{i} {j} {p}: {slope}");
            }
        }
    }
}

/// An atom counts as unused by its own norm, not by the energy of the image.
#[test]
fn the_update_does_not_depend_on_the_scale_of_the_image() {
    let (n, m) = (G.count(), G.pixels());
    let s = CpuSpace::new(1, 1);
    let learned = |scale: f32| {
        let y: Vec<C32> = draw(9, n * m).iter().map(|z| z * scale).collect();
        let yv = load(&s, &y);
        let mut dict = Dictionary::new(&s, G).unwrap();
        let start = dict.atoms.get().to_vec();
        dict.code(&s, &yv, (3, &s.scalars(0.0).unwrap())).unwrap();
        dict.learn(&s, &yv).unwrap();
        (start, dict.atoms.get().to_vec())
    };
    let (start, unit) = learned(1.0);
    assert!(start.iter().zip(&unit).all(|(a, b)| a != b));
    for power in [-60, -20, 20, 40] {
        assert_eq!(learned(2f32.powi(power)).1, unit, "2^{power}");
    }
}

fn backend<S: Backend>(_: &S) {}

#[test]
fn the_host_has_every_operation_of_the_lane() {
    backend(&CpuSpace::new(1, 1));
}
