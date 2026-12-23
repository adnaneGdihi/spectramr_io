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

/// `y = a x + b z`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn axpbz(a: f32, x: &[C32], b: f32, z: &[C32], y: &mut [C32]) {
    for ((y, x), z) in y.iter_mut().zip(x).zip(z) {
        y.re = a * x.re + b * z.re;
        y.im = a * x.im + b * z.im;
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

/// `v^H r` in float64 over [`LANES`] lanes.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn cdot(v: &[C32], r: &[C32]) -> (f64, f64) {
    let (mut re, mut im) = ([0f64; LANES], [0f64; LANES]);
    let n = v.len();
    let (r, whole) = (&r[..n], n - n % LANES);
    let term = |v: C32, r: C32| {
        let (a, b) = (f64::from(v.re), f64::from(v.im));
        let (c, d) = (f64::from(r.re), f64::from(r.im));
        (a * c + b * d, a * d - b * c)
    };
    for i in (0..whole).step_by(LANES) {
        for l in 0..LANES {
            let t = term(v[i + l], r[i + l]);
            (re[l], im[l]) = (re[l] + t.0, im[l] + t.1);
        }
    }
    let tail = (whole..n).map(|i| term(v[i], r[i]));
    let lanes = (re.iter().sum::<f64>(), im.iter().sum::<f64>());
    tail.fold(lanes, |s, t| (s.0 + t.0, s.1 + t.1))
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
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn peak(x: &[C32]) -> f64 {
    let mut most = [0f64; LANES];
    let mut nan = [false; LANES];
    let mut see = |l: usize, z: C32| {
        let (re, im) = (f64::from(z.re), f64::from(z.im));
        let power = re * re + im * im;
        most[l] = if power > most[l] { power } else { most[l] };
        nan[l] |= power.is_nan();
    };
    let (blocks, rest) = x.as_chunks::<LANES>();
    for z in blocks {
        (0..LANES).for_each(|l| see(l, z[l]));
    }
    rest.iter().for_each(|&z| see(0, z));
    match nan.contains(&true) {
        true => f64::NAN,
        false => most.into_iter().fold(0.0, f64::max).sqrt(),
    }
}

/// `y -= c x`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn sub_scaled(c: C32, x: &[C32], y: &mut [C32]) {
    for (y, x) in y.iter_mut().zip(x) {
        y.re -= c.re * x.re - c.im * x.im;
        y.im -= c.re * x.im + c.im * x.re;
    }
}

/// The larger of two, a NaN winning.
#[inline(always)]
pub(super) fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || a > b { a } else { b }
}

/// The largest `||S(r)||^2` over the elements `r` of one plane of an item, whose `(sets, coils)`
/// planes of `n` pixels `maps` starts with.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn peak_power(
    (sets, coils): (usize, usize),
    maps: &[C32],
    n: usize,
    r: std::ops::Range<usize>,
) -> f64 {
    let (start, end) = (r.start % n, r.start % n + r.len());
    let mut peak = 0.0;
    for p in (start..end).step_by(LANES) {
        let count = LANES.min(end - p);
        let row = |m: usize, k: usize| {
            let mut z = [[0f64; LANES]; 2];
            for (l, v) in maps[(m * coils + k) * n + p..][..count].iter().enumerate() {
                (z[0][l], z[1][l]) = (f64::from(v.re), f64::from(v.im));
            }
            z
        };
        let (mut power, mut first) = ([0f64; LANES], [0f64; LANES]);
        let mut cross = [[0f64; LANES]; 2];
        for m in 0..sets {
            for k in 0..coils {
                let [a, b] = row(m, k);
                for l in 0..LANES {
                    power[l] += a[l] * a[l] + b[l] * b[l];
                }
                if m == 1 {
                    let [u, v] = row(0, k);
                    for l in 0..LANES {
                        cross[0][l] += u[l] * a[l] + v[l] * b[l];
                        cross[1][l] += u[l] * b[l] - v[l] * a[l];
                    }
                }
            }
            if m == 0 {
                first = power;
            }
        }
        for l in 0..count {
            let root = largest_root(sets, power[l], first[l], (cross[0][l], cross[1][l]));
            peak = larger(peak, root);
        }
    }
    peak
}

/// The largest eigenvalue of `S^H S` of one pixel: `trace` for one map set and, as a bound, beyond
/// two; for two the larger root, from the first set's power and the sets' inner product.
#[inline(always)]
fn largest_root(sets: usize, trace: f64, first: f64, cross: (f64, f64)) -> f64 {
    if sets != 2 {
        return trace;
    }
    let half = first - trace * 0.5;
    trace * 0.5 + (half * half + (cross.0 * cross.0 + cross.1 * cross.1)).sqrt()
}
