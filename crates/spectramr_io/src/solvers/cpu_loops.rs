//! The inner loops of the CPU space, each over one chunk of one item. Float32 arithmetic without
//! FMA, as `backend/cuda/solvers/kernels.cu` does it; sums in float64 over [`LANES`] lanes.

use super::space::C32;
use multiversion::multiversion;

/// Float64 accumulators of a sum.
const LANES: usize = 8;

/// `y = a x + b y`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn axpby(a: f32, x: &[C32], b: f32, y: &mut [C32]) {
    for (y, x) in y.iter_mut().zip(x) {
        y.re = a * x.re + b * y.re;
        y.im = a * x.im + b * y.im;
    }
}

/// `v = z - s (v - b)`; `v = z` where `s` is 0.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn relax(s: f32, z: &[C32], b: &[C32], v: &mut [C32]) {
    for ((v, z), b) in v.iter_mut().zip(z).zip(b) {
        *v = C32::new(z.re - s * (v.re - b.re), z.im - s * (v.im - b.im));
    }
}

/// `x *= a`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn scale(a: f32, x: &mut [C32]) {
    for x in x {
        x.re *= a;
        x.im *= a;
    }
}

/// `o = new + m (new - old)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn extrapolate(new: &[C32], old: &[C32], m: f32, o: &mut [C32]) {
    for ((o, n), p) in o.iter_mut().zip(new).zip(old) {
        o.re = n.re + m * (n.re - p.re);
        o.im = n.im + m * (n.im - p.im);
    }
}

/// `x *= w` per element.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn weigh(x: &mut [C32], w: &[f32]) {
    for (x, &w) in x.iter_mut().zip(w) {
        x.re *= w;
        x.im *= w;
    }
}

/// `y = s x`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn times(s: &[C32], x: &[C32], y: &mut [C32]) {
    for ((y, s), x) in y.iter_mut().zip(s).zip(x) {
        y.re = s.re * x.re - s.im * x.im;
        y.im = s.re * x.im + s.im * x.re;
    }
}

/// `y += s x`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn add_times(s: &[C32], x: &[C32], y: &mut [C32]) {
    for ((y, s), x) in y.iter_mut().zip(s).zip(x) {
        y.re += s.re * x.re - s.im * x.im;
        y.im += s.re * x.im + s.im * x.re;
    }
}

/// `o += conj(s) y`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn add_conj(s: &[C32], y: &[C32], o: &mut [C32]) {
    for ((o, s), y) in o.iter_mut().zip(s).zip(y) {
        o.re += s.re * y.re + s.im * y.im;
        o.im += s.re * y.im - s.im * y.re;
    }
}

/// `y = s x`, or `y += s x` when not `first`.
pub(super) fn expand(first: bool, s: &[C32], x: &[C32], y: &mut [C32]) {
    if first {
        times(s, x, y);
    } else {
        add_times(s, x, y);
    }
}

/// `t[k h + r] = x[r, first + k]`: some columns of an `(h, w)` plane as lines, as many as `t` holds.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn gather(x: &[C32], (h, w): (usize, usize), first: usize, t: &mut [C32]) {
    let n = t.len() / h;
    for (r, row) in x.chunks_exact(w).enumerate() {
        for (k, v) in row[first..first + n].iter().enumerate() {
            t[k * h + r] = *v;
        }
    }
}

/// The inverse of [`gather`].
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn scatter(t: &[C32], x: &mut [C32], (h, w): (usize, usize), first: usize) {
    let n = t.len() / h;
    for (r, row) in x.chunks_exact_mut(w).enumerate() {
        for (k, v) in row[first..first + n].iter_mut().enumerate() {
            *v = t[k * h + r];
        }
    }
}

/// `t *= scale w` for gathered columns `t` and an `(h, w)` plane of weights.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn weigh_across(
    t: &mut [C32],
    weights: &[f32],
    (h, w): (usize, usize),
    first: usize,
    scale: f32,
) {
    for (k, line) in t.chunks_exact_mut(h).enumerate() {
        for (z, row) in line.iter_mut().zip(weights.chunks_exact(w)) {
            let g = row[first + k] * scale;
            z.re *= g;
            z.im *= g;
        }
    }
}

/// The soft threshold; the magnitude in float64, so no scale of the data over- or underflows.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn soft(x: &mut [C32], t: f64) {
    for x in x {
        let (re, im) = (f64::from(x.re), f64::from(x.im));
        let m = (re * re + im * im).sqrt();
        let g = if m > t { 1.0 - t / m } else { 0.0 } as f32;
        x.re *= g;
        x.im *= g;
    }
}

/// `x / max(1, |x| / r)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn clip(x: &mut [C32], r: f64) {
    for x in x {
        let (re, im) = (f64::from(x.re), f64::from(x.im));
        let m = (re * re + im * im).sqrt();
        let g = if m > r { r / m } else { 1.0 } as f32;
        x.re *= g;
        x.im *= g;
    }
}

/// `sum f(k)` over `0..n` in [`LANES`] lanes, the remainder last.
#[inline(always)]
fn lanes(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    let mut acc = [0f64; LANES];
    let whole = n - n % LANES;
    for i in (0..whole).step_by(LANES) {
        for (l, a) in acc.iter_mut().enumerate() {
            *a += f(i + l);
        }
    }
    let tail: f64 = (whole..n).map(&f).sum();
    acc.iter().sum::<f64>() + tail
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn dot(x: &[C32], y: &[C32]) -> f64 {
    let y = &y[..x.len()];
    lanes(x.len(), |i| {
        f64::from(x[i].re) * f64::from(y[i].re) + f64::from(x[i].im) * f64::from(y[i].im)
    })
}

/// `Re sum (a - b) conj(c - d)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn dot_diff(a: &[C32], b: &[C32], c: &[C32], d: &[C32]) -> f64 {
    let n = a.len();
    let (b, c, d) = (&b[..n], &c[..n], &d[..n]);
    let sub = |p: f32, q: f32| f64::from(p) - f64::from(q);
    lanes(n, |i| {
        sub(a[i].re, b[i].re) * sub(c[i].re, d[i].re)
            + sub(a[i].im, b[i].im) * sub(c[i].im, d[i].im)
    })
}

/// `sum |x|`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn sum_abs(x: &[C32]) -> f64 {
    lanes(x.len(), |i| {
        let (re, im) = (f64::from(x[i].re), f64::from(x[i].im));
        (re * re + im * im).sqrt()
    })
}

/// `max |x|`, NaN when any is NaN.
pub(super) fn peak(x: &[C32]) -> f64 {
    x.iter().fold(0.0, |m: f64, z| {
        let (re, im) = (f64::from(z.re), f64::from(z.im));
        larger(m, (re * re + im * im).sqrt())
    })
}

/// The larger of two, a NaN winning.
pub(super) fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || a > b { a } else { b }
}

/// The largest `||S(r)||^2` over elements `r` of an item, whose `(sets, coils)` planes of `n`
/// pixels `maps` starts with.
pub(super) fn peak_power(
    (sets, coils): (usize, usize),
    maps: &[C32],
    n: usize,
    r: std::ops::Range<usize>,
) -> f64 {
    let at = |m: usize, k: usize, p: usize| {
        let z = maps[(m * coils + k) * n + p % n];
        (f64::from(z.re), f64::from(z.im))
    };
    r.fold(0.0, |peak, p| {
        let (mut power, mut first, mut cross) = (0.0, 0.0, (0.0, 0.0));
        for m in 0..sets {
            for k in 0..coils {
                let (a, b) = at(m, k, p);
                power += a * a + b * b;
                if m == 1 {
                    let (u, v) = at(0, k, p);
                    cross = (cross.0 + (u * a + v * b), cross.1 + (u * b - v * a));
                }
            }
            if m == 0 {
                first = power;
            }
        }
        larger(peak, largest_root(sets, power, first, cross))
    })
}

/// The largest eigenvalue of `S^H S` of one pixel: `trace` for one map set and, as a bound, beyond
/// two; for two the larger root, from the first set's power and the sets' inner product.
fn largest_root(sets: usize, trace: f64, first: f64, cross: (f64, f64)) -> f64 {
    if sets != 2 {
        return trace;
    }
    let half = first - trace * 0.5;
    trace * 0.5 + (half * half + (cross.0 * cross.0 + cross.1 * cross.1)).sqrt()
}
