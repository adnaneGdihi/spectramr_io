//! The frames as DFT multipliers in float64, one `(h, w)` plane per band in the centred order of
//! `fft2c`. Every filter has a finite support in the image and wraps at its edges.
//!
//! With `h`, `g` the orthonormal low and high filters over `sqrt 2`, so `|h|^2 + |g|^2 = 1` at every
//! frequency, and `h(2^l w)` the filter with `2^l - 1` zeros between its taps:
//!
//! * [`undecimated`]: the bands of `kernels::wavelet` without their decimation; `sum |m|^2 = 1`.
//! * [`shearlets`]: per cone the generator `g` along one axis and a low-pass along the other, sheared
//!   by `k / 2^d` pixels per pixel with the digital shear of Lim (IEEE Trans Image Process 19:1166,
//!   2010): interpolate `2^d` times with the same low filter, shift by whole samples, filter back,
//!   decimate. In the DFT that is a sum over the `2^d` aliases, computed here in closed form. The
//!   scales, shears and cones are those of Kutyniok, Lim and Reisenhofer (ACM Trans Math Softw 42:5,
//!   2016), with a separable generator and no directional filter on top.
//!
//! A band's weight is the norm of its filter, with the frame scaled to an upper bound of 1. For the
//! wavelet that is `2^-j`, and the weighted l1 norm is then the mean of the decimated transform's over
//! every shift of the image.

use crate::core::error::Result;
use crate::core::scoped_par::{threads_for_bytes, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::kernels::wavelet::analysis_low;
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// A frame, its coarse band first.
pub struct Bands {
    pub plane: (usize, usize),
    /// `(bands, h, w)`.
    pub m: Vec<C64>,
}

/// The two filters of a wavelet: taps and the pixel each reads.
struct Pair {
    low: Vec<f64>,
    high: Vec<f64>,
}

impl Pair {
    fn new(name: &str) -> Result<Self> {
        let dec = analysis_low(name)?;
        let sign = |t: usize| if t.is_multiple_of(2) { 1.0 } else { -1.0 };
        Ok(Pair {
            low: dec.iter().rev().map(|v| v * FRAC_1_SQRT_2).collect(),
            high: (dec.iter().enumerate())
                .map(|(t, v)| sign(t) * v * FRAC_1_SQRT_2)
                .collect(),
        })
    }

    /// `sum_t taps[t] e^(i 2 pi (at / n) dilation (t + 1 - T/2))`, the angle reduced exactly.
    fn at(taps: &[f64], at: i64, n: i64, dilation: i64) -> C64 {
        let first = 1 - (taps.len() / 2) as i64;
        (taps.iter().zip(first..))
            .map(|(v, x)| {
                let turn = (at * dilation).rem_euclid(n) * x;
                C64::from_polar(*v, TAU * turn.rem_euclid(n) as f64 / n as f64)
            })
            .sum()
    }

    /// The low-pass of `levels` levels at `at / n` turns per pixel.
    fn low(&self, at: i64, n: i64, levels: usize) -> C64 {
        (0..levels)
            .map(|l| Self::at(&self.low, at, n, 1 << l))
            .product()
    }

    /// The high-pass of level `level`, counted from 1.
    fn high(&self, at: i64, n: i64, level: usize) -> C64 {
        self.low(at, n, level - 1) * Self::at(&self.high, at, n, 1 << (level - 1))
    }
}

/// The centred frequencies of an axis.
fn centred(n: usize) -> impl Iterator<Item = i64> {
    let half = (n / 2) as i64;
    (0..n as i64).map(move |i| i - half)
}

fn outer(rows: &[C64], cols: &[C64], out: &mut Vec<C64>) {
    (rows.iter()).for_each(|r| out.extend(cols.iter().map(|c| r * c)));
}

/// `1 + 3 levels` bands: the coarse one, then per level from the finest the details along `h`,
/// along `w` and along both.
pub fn undecimated(name: &str, levels: usize, (h, w): (usize, usize)) -> Result<Bands> {
    let pair = Pair::new(name)?;
    let line = |n: usize, level: usize, high: bool| -> Vec<C64> {
        (centred(n))
            .map(|k| match high {
                true => pair.high(k, n as i64, level),
                false => pair.low(k, n as i64, level),
            })
            .collect()
    };
    let mut m = Vec::with_capacity((1 + 3 * levels) * h * w);
    outer(&line(h, levels, false), &line(w, levels, false), &mut m);
    for level in 1..=levels {
        for (along_h, along_w) in [(true, false), (false, true), (true, true)] {
            outer(&line(h, level, along_h), &line(w, level, along_w), &mut m);
        }
    }
    Ok(Bands { plane: (h, w), m })
}

/// The shear levels `d` of scale `j`, counted from the coarsest: slopes `k / 2^d`.
pub fn shears(j: usize) -> usize {
    (j + 1).div_ceil(2)
}

/// The bands of [`shearlets`].
pub fn shearlet_count(levels: usize) -> usize {
    1 + (0..levels).map(|j| 4 << shears(j)).sum::<usize>()
}

/// The coarse band, then per scale from the coarsest the shears `-2^d ..= 2^d` of the cone about `w`
/// and `-2^d + 1 .. 2^d` of the one about `h`, whose diagonals the first cone has.
pub fn shearlets(name: &str, levels: usize, (h, w): (usize, usize)) -> Result<Bands> {
    let pair = Pair::new(name)?;
    let mut m = Vec::with_capacity(shearlet_count(levels) * h * w);
    let coarse = |n: usize| -> Vec<C64> {
        (centred(n))
            .map(|k| pair.low(k, n as i64, levels))
            .collect()
    };
    outer(&coarse(h), &coarse(w), &mut m);
    for j in 0..levels {
        let (level, across, d) = (levels - j, levels - j / 2, shears(j));
        let k = 1i64 << d;
        for (n1, n2, along_w) in [(w, h, true), (h, w, false)] {
            let cone = Cone::new(&pair, (n1, n2), (level, across, d));
            for shear in if along_w { -k..=k } else { 1 - k..=k - 1 } {
                let at = m.len();
                m.resize(at + h * w, C64::default());
                cone.fill(shear, along_w, &mut m[at..])?;
            }
        }
    }
    Ok(Bands { plane: (h, w), m })
}

/// One scale of one cone: `g(w1) sum_a |H(w_a)|^2 h(w2 + k w_a)`, `w_a = (w1 + 2 pi a) / 2^d`.
struct Cone {
    n1: usize,
    n2: usize,
    steps: i64,
    generator: Vec<C64>,
    /// `|H(w_a)|^2` by `i1` and `a`.
    weight: Vec<f64>,
    /// `h` at every multiple of `1 / turns`.
    table: Vec<C64>,
}

impl Cone {
    fn new(
        pair: &Pair,
        (n1, n2): (usize, usize),
        (level, across, d): (usize, usize, usize),
    ) -> Self {
        let (steps, fine) = (1i64 << d, (n1 as i64) << d);
        let gcd = |mut a: usize, mut b: usize| {
            while b > 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let turns = ((n1 / gcd(n1, n2) * n2) as i64) << d;
        let aliases = |k: i64| (0..steps).map(move |a| k + a * n1 as i64);
        Cone {
            n1,
            n2,
            steps,
            generator: (centred(n1))
                .map(|k| pair.high(k, n1 as i64, level))
                .collect(),
            weight: (centred(n1).flat_map(aliases))
                .map(|k| pair.low(k, fine, d).norm_sqr())
                .collect(),
            table: (0..turns).map(|t| pair.low(t, turns, across)).collect(),
        }
    }

    /// The band of `shear`, its generator along the columns or the rows of `out`.
    fn fill(&self, shear: i64, along_w: bool, out: &mut [C64]) -> Result<()> {
        let (turns, n1, n2) = (self.table.len(), self.n1 as i64, self.n2 as i64);
        let turn = |v: i64| v.rem_euclid(turns as i64) as usize;
        let unit = turns as i64 / (n1 * self.steps);
        let lines: Vec<usize> = (centred(self.n2))
            .map(|k| turn(k * (turns as i64 / n2)))
            .collect();
        let slants: Vec<usize> = (centred(self.n1))
            .flat_map(|k| (0..self.steps).map(move |a| shear * (k + a * n1) * unit))
            .map(turn)
            .collect();
        let steps = self.steps as usize;
        let value = |i1: usize, line: usize| -> C64 {
            let aliases = i1 * steps..(i1 + 1) * steps;
            let pairs = slants[aliases.clone()].iter().zip(&self.weight[aliases]);
            let sum: C64 = pairs
                .map(|(slant, weight)| {
                    let t = line + slant;
                    self.table[if t < turns { t } else { t - turns }] * weight
                })
                .sum();
            self.generator[i1] * sum
        };
        let row = if along_w { self.n1 } else { self.n2 };
        let threads = threads_for_bytes(16 * steps * out.len())?;
        try_for_each_run(out, row, threads, |first, run| {
            for (i, o) in run.chunks_mut(row).enumerate() {
                for (k, o) in o.iter_mut().enumerate() {
                    *o = match along_w {
                        true => value(k, lines[first + i]),
                        false => value(first + i, lines[k]),
                    };
                }
            }
            Ok(())
        })
    }
}

impl Bands {
    pub fn count(&self) -> usize {
        self.m.len() / self.points()
    }

    fn points(&self) -> usize {
        self.plane.0 * self.plane.1
    }

    /// `sum |m|^2` at every frequency.
    pub fn power(&self) -> Vec<f64> {
        let mut p = vec![0.0; self.points()];
        for band in self.m.chunks(self.points()) {
            p.iter_mut().zip(band).for_each(|(p, z)| *p += z.norm_sqr());
        }
        p
    }

    /// The bands a penalty takes, each times the norm of its filter in the frame of upper bound 1;
    /// without `coarse` the first band goes. Returns them scaled to `||K|| = 1`, and the factor
    /// that undoes it.
    pub fn weighted(mut self, coarse: bool) -> (Self, f64) {
        let n = self.points();
        let (mut all, mut kept) = (vec![0.0; n], vec![0.0; n]);
        let mut sizes = Vec::with_capacity(self.count());
        for (b, band) in self.m.chunks(n).enumerate() {
            let size = (band.iter().map(|z| z.norm_sqr()).sum::<f64>() / n as f64).sqrt();
            let keep = if b > 0 || coarse { size * size } else { 0.0 };
            for ((all, kept), z) in all.iter_mut().zip(&mut kept).zip(band) {
                *all += z.norm_sqr();
                *kept += keep * z.norm_sqr();
            }
            sizes.push(size);
        }
        let top = |p: Vec<f64>| p.into_iter().fold(0.0, f64::max).sqrt();
        // `size` is of the unscaled filter, so the bound of the frame enters the factor squared.
        let (bound, norm) = (top(all), top(kept));
        if !coarse {
            self.m.drain(..n);
            sizes.remove(0);
        }
        for (band, size) in self.m.chunks_mut(n).zip(sizes) {
            band.iter_mut().for_each(|z| *z *= size / norm);
        }
        (self, norm / (bound * bound))
    }
}
