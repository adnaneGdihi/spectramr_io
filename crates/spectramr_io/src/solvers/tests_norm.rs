//! The estimate of `||A||^2` by the power iteration against operators whose spectrum is given.

use super::super::algo::power::{Source, norm2};
use super::super::ops::Operator;
use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use super::{C64, draw, wide};
use crate::core::error::Result;

type S<'a> = CpuSpace<'a>;

/// `A^H A` as a function `(x, out)` of vectors of `n` elements, without a closed bound.
struct Normal<F>(usize, F);

impl<'a, F: FnMut(&[C32], &mut [C32])> Operator<S<'a>> for Normal<F> {
    fn image_len(&self) -> usize {
        self.0
    }
    fn data_len(&self) -> usize {
        self.0
    }
    fn forward(&mut self, _: &S, _: &CpuVector, _: &mut CpuVector) -> Result<()> {
        unreachable!()
    }
    fn adjoint(&mut self, _: &S, _: &CpuVector, _: &mut CpuVector) -> Result<()> {
        unreachable!()
    }
    fn normal(&mut self, _: &S, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let CpuVector::Own(y) = y else { unreachable!() };
        (self.1)(x.get(), y);
        Ok(())
    }
    fn misfit(
        &mut self,
        _: &S<'a>,
        _: Option<&CpuVector<'a>>,
        _: &CpuVector<'a>,
        _: &<S<'a> as Space>::Scalars,
    ) -> Result<()> {
        unreachable!()
    }
    fn bound(&mut self, _: &S<'a>, _: &<S<'a> as Space>::Scalars) -> Result<bool> {
        Ok(false)
    }
}

/// `norm2` of `a` for each seed.
fn estimates<F: FnMut(&[C32], &mut [C32])>(
    mut a: Normal<F>,
    seeds: std::ops::Range<u64>,
) -> Vec<f64> {
    let s = CpuSpace::new(1, 1);
    let out = s.scalars(0.0).unwrap();
    let mut one = |seed| {
        let from = norm2(&s, &mut a, seed, &out).unwrap();
        assert_eq!(from, Source::PowerIteration);
        out.get()[0]
    };
    seeds.map(&mut one).collect()
}

fn diagonal(d: Vec<f32>) -> Normal<impl FnMut(&[C32], &mut [C32])> {
    let times = move |x: &[C32], y: &mut [C32]| {
        (y.iter_mut().zip(x).zip(&d)).for_each(|((y, x), d)| *y = x * d);
    };
    Normal(N, times)
}

const N: usize = 24;

/// `V diag(d) V^H`, row by row, with `V` from Gram-Schmidt on a normal draw.
fn dense(d: &[f64]) -> Vec<C64> {
    let mut v: Vec<Vec<C64>> = (draw(5, N * N).chunks(N))
        .map(|c| c.iter().map(wide).collect())
        .collect();
    for i in 0..2 * N {
        let (done, rest) = v.split_at_mut(i % N);
        for q in done.iter() {
            let p: C64 = q.iter().zip(&rest[0]).map(|(q, r)| q.conj() * r).sum();
            rest[0].iter_mut().zip(q).for_each(|(r, q)| *r -= q * p);
        }
        let n = rest[0].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        rest[0].iter_mut().for_each(|r| *r /= n);
    }
    (0..N * N)
        .map(|e| {
            (v.iter().zip(d))
                .map(|(q, d)| q[e / N] * q[e % N].conj() * d)
                .sum()
        })
        .collect()
}

/// One eigenvalue 1 over 10^5 at 0.9 is out of the reach of 30 rounds.
#[test]
fn an_estimated_norm_is_not_below_the_norm_of_a_clustered_spectrum() {
    let n = 100_000;
    type Entry = Box<dyn Fn(usize) -> f32>;
    let spectra: [(&str, Entry); 3] = [
        (
            "one over a cluster",
            Box::new(|e| if e == 7 { 1.0 } else { 0.9 }),
        ),
        ("even", Box::new(move |e| (e as f32 + 1.0) / n as f32)),
        ("one alone", Box::new(|e| if e == 7 { 1.0 } else { 0.0 })),
    ];
    for (what, d) in spectra {
        let d: Vec<f32> = (0..n).map(&d).collect();
        let times = |x: &[C32], y: &mut [C32]| {
            (y.iter_mut().zip(x).zip(&d)).for_each(|((y, x), d)| *y = x * d);
        };
        for got in estimates(Normal(n, times), 0..5) {
            println!("{what}: {got:.3}");
            assert!((1.0..1.45).contains(&got), "{what}: {got}");
        }
    }
}

/// The largest eigenvalue is 3 by construction, also with a second one 10^-6 below it.
#[test]
fn an_estimated_norm_bounds_the_largest_eigenvalue_of_a_dense_operator() {
    let even = |i: usize| 3.0 * (1.0 - i as f64 / N as f64);
    let spectra: [(&str, Vec<f64>); 4] = [
        ("even", (0..N).map(even).collect()),
        (
            "nearly degenerate",
            (0..N)
                .map(|i| if i == 1 { 3.0 - 3e-6 } else { even(i) })
                .collect(),
        ),
        (
            "over a cluster",
            (0..N).map(|i| if i == 0 { 3.0 } else { 2.9 }).collect(),
        ),
        (
            "rank one",
            (0..N).map(|i| if i == 0 { 3.0 } else { 0.0 }).collect(),
        ),
    ];
    for (what, d) in spectra {
        let m: Vec<C32> = (dense(&d).iter())
            .map(|z| C32::new(z.re as f32, z.im as f32))
            .collect();
        let times = |x: &[C32], y: &mut [C32]| {
            for (y, row) in y.iter_mut().zip(m.chunks(N)) {
                *y = row.iter().zip(x).map(|(a, x)| a * x).sum();
            }
        };
        let got = estimates(Normal(N, times), 0..300);
        let (lo, hi) = (got.iter()).fold((f64::MAX, 0f64), |(l, h), v| (l.min(*v), h.max(*v)));
        println!("{what}: {:.4} to {:.4} of the largest", lo / 3.0, hi / 3.0);
        assert!(lo >= 3.0 && hi < 3.0 * 1.25, "{what}: {lo} to {hi}");
    }
}

/// Rank one is the worst case: the estimate is below the eigenvalue exactly when the start misses
/// the eigenvector, for 1 in 10^4 seeds.
#[test]
fn an_estimated_norm_fails_as_rarely_as_documented() {
    let d = (0..N).map(|i| f32::from(i == 3)).collect();
    let got = estimates(diagonal(d), 0..100_000);
    let missed = got.iter().filter(|v| **v < 1.0 - 1e-5).count();
    let least = got.iter().fold(1f64, |l, v| l.min(*v));
    println!("{missed} of 100000 below the eigenvalue, the least {least:.4}");
    assert!((1..=25).contains(&missed), "{missed}");
    assert!(least > 0.8, "{least}");
}
