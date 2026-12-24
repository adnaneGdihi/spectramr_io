//! Systems of a Hermitian positive-definite float64 matrix of some hundred unknowns, by the
//! recurrence of [`cholesky_herm`](super::chol::cholesky_herm) with every inner sum along
//! contiguous rows in [`LANES`] lanes: the sums round differently, so the callers whose bytes are
//! pinned stay on the other one.

use super::C64;
use multiversion::multiversion;

const LANES: usize = 8;

/// `sum a_k conj(b_k)`, or `sum a_k b_k` unless `CONJ`.
#[inline(always)]
fn sum<const CONJ: bool>(a: &[C64], b: &[C64]) -> C64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let term = |a: C64, b: C64| match CONJ {
        true => (a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im),
        false => (a.re * b.re - a.im * b.im, a.im * b.re + a.re * b.im),
    };
    let (mut re, mut im) = ([0f64; LANES], [0f64; LANES]);
    let whole = n - n % LANES;
    for k in (0..whole).step_by(LANES) {
        for l in 0..LANES {
            let t = term(a[k + l], b[k + l]);
            (re[l], im[l]) = (re[l] + t.0, im[l] + t.1);
        }
    }
    let lanes = C64::new(re.iter().sum(), im.iter().sum());
    (whole..n).fold(lanes, |s, k| {
        let t = term(a[k], b[k]);
        s + C64::new(t.0, t.1)
    })
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn factor(a: &mut [C64], n: usize) -> bool {
    for i in 0..n {
        let (done, rest) = a.split_at_mut(i * n);
        let row = &mut rest[..n];
        for j in 0..i {
            let above = &done[j * n..][..n];
            row[j] = (row[j] - sum::<true>(&row[..j], &above[..j])) / above[j].re;
        }
        let d = row[i].re - sum::<true>(&row[..i], &row[..i]).re;
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        row[i] = C64::new(d.sqrt(), 0.0);
    }
    true
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn back(l: &[C64], n: usize, x: &mut [C64]) {
    for i in 0..n {
        let row = &l[i * n..][..n];
        x[i] = (x[i] - sum::<false>(&row[..i], &x[..i])) / row[i].re;
    }
    for i in (0..n).rev() {
        let row = &l[i * n..][..n];
        let v = x[i] / row[i].re;
        x[i] = v;
        for (x, l) in x[..i].iter_mut().zip(row) {
            x.re -= l.re * v.re + l.im * v.im;
            x.im -= l.re * v.im - l.im * v.re;
        }
    }
}

/// `y -= a x`, or `y += conj(a) x` with `CONJ`.
#[inline(always)]
fn axpy<const CONJ: bool>(a: C64, x: &[C64], y: &mut [C64]) {
    let a = if CONJ { a.conj() } else { -a };
    for (y, x) in y.iter_mut().zip(x) {
        y.re += a.re * x.re - a.im * x.im;
        y.im += a.re * x.im + a.im * x.re;
    }
}

/// `out = scale (L L^H)^-1`, from `X = L^-1` as `X^H X`; `l` is overwritten with `X`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn inverse(l: &mut [C64], n: usize, scale: f64, out: &mut [C64]) {
    let mut own = vec![C64::default(); n];
    out.fill(C64::default());
    for i in 0..n {
        let (done, rest) = l.split_at_mut(i * n);
        let row = &mut rest[..n];
        own[..=i].fill(C64::default());
        for (k, x) in done.chunks_exact(n).enumerate() {
            axpy::<false>(row[k], &x[..=k], &mut own[..=k]);
        }
        let d = row[i].re.recip();
        own[i].re = 1.0;
        for (r, v) in row[..=i].iter_mut().zip(&own) {
            *r = v * d;
        }
        let x = &row[..=i];
        for (j, a) in x.iter().enumerate() {
            axpy::<true>(*a, &x[..=j], &mut out[j * n..][..=j]);
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let v = out[i * n + j] * scale;
            out[i * n + j] = v;
            out[j * n + i] = v.conj();
        }
    }
}

/// The factor `L L^H` of a matrix.
pub struct Spd {
    n: usize,
    l: Vec<C64>,
}

impl Spd {
    /// Of the row-major `n x n` matrix `a`, whose upper triangle is not read; `None` when a pivot is
    /// not positive.
    pub fn new(mut a: Vec<C64>, n: usize) -> Option<Self> {
        assert_eq!(a.len(), n * n);
        factor(&mut a, n).then_some(Spd { n, l: a })
    }

    /// The diagonal of `L`.
    pub fn pivots(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.n).map(|i| self.l[i * self.n + i].re)
    }

    /// `x = A^-1 x`.
    pub fn solve(&self, x: &mut [C64]) {
        assert_eq!(x.len(), self.n);
        back(&self.l, self.n, x);
    }

    /// `out = scale A^-1`, both triangles.
    pub fn inverse(mut self, scale: f64, out: &mut [C64]) {
        assert_eq!(out.len(), self.n * self.n);
        inverse(&mut self.l, self.n, scale, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `B B^H + I` of a fixed `B`.
    fn matrix(n: usize) -> Vec<C64> {
        let b = |i: usize, k: usize| {
            C64::new(
                ((i * 7 + k * 13) as f64).sin(),
                ((i * 5 + k * 3) as f64).cos(),
            )
        };
        (0..n * n)
            .map(|e| {
                let (i, j) = (e / n, e % n);
                let s: C64 = (0..n).map(|k| b(i, k) * b(j, k).conj()).sum();
                s + if i == j { 1.0 } else { 0.0 }
            })
            .collect()
    }

    #[test]
    fn it_solves_and_agrees_with_the_plain_recurrence() {
        for n in [1, 2, 7, 8, 9, 33] {
            let a = matrix(n);
            let want: Vec<C64> = (0..n).map(|i| C64::new(i as f64, 1.0 - i as f64)).collect();
            let mut x: Vec<C64> = (0..n)
                .map(|i| (0..n).map(|j| a[i * n + j] * want[j]).sum())
                .collect();
            let spd = Spd::new(a.clone(), n).unwrap();
            let l = super::super::chol::cholesky_herm(&a, n).unwrap();
            for (i, p) in spd.pivots().enumerate() {
                assert!((p - l[i * n + i].re).abs() < 1e-12 * p);
            }
            spd.solve(&mut x);
            for (x, w) in x.iter().zip(&want) {
                assert!((x - w).norm() < 1e-10 * n as f64, "{n}: {x} {w}");
            }
        }
    }

    #[test]
    fn its_inverse_times_the_matrix_is_the_scale() {
        for n in [1, 2, 7, 9, 33] {
            let a = matrix(n);
            let mut x = vec![C64::new(f64::NAN, 0.0); n * n];
            Spd::new(a.clone(), n).unwrap().inverse(3.0, &mut x);
            for e in 0..n * n {
                let (i, j) = (e / n, e % n);
                let v: C64 = (0..n).map(|k| a[i * n + k] * x[k * n + j]).sum();
                let want = if i == j { 3.0 } else { 0.0 };
                assert!((v - want).norm() < 1e-10, "{n} {e}: {v}");
            }
        }
    }

    #[test]
    fn a_matrix_that_is_not_positive_or_not_finite_has_no_factor() {
        let mut a = matrix(4);
        a[5] = C64::new(-1.0, 0.0);
        assert!(Spd::new(a, 4).is_none());
        let mut a = matrix(4);
        a[4] = C64::new(f64::NAN, 0.0);
        assert!(Spd::new(a, 4).is_none());
    }
}
