//! Hermitian eigendecomposition: Householder reduction to a real symmetric tridiagonal matrix
//! (unitary reflectors `I - 2 u u^H / u^H u`, then a diagonal phase that makes the off-diagonal
//! real), followed by implicit QL with Wilkinson shifts (JAMA's `tql2`), all in float64.
//!
//! Only the lower triangle of the input is read; the diagonal's imaginary part is ignored, as
//! LAPACK's `zheevd(uplo='L')` (what `torch.linalg.eigh` calls) does. Eigenvalues are ascending.
//! Phase: every reflector leaves row 0 alone and the phase step starts at 1, so component 0 of each
//! eigenvector is real, the structure LAPACK's `zhetrd('L')` gives; its sign is not specified
//! (LAPACK's is not either). [`fix_phase`] makes a stated convention.
//! Cost `O(n^3)`, sequential, so the result does not depend on any thread count. Scratch: the
//! [`Eigh`] workspace, `2 n^2 + 3 n` complex/real words, reusable across calls of one size.

use super::super::super::core::error::{Error, Result};
use num_complex::Complex;

pub type C64 = Complex<f64>;

/// The scratch of one matrix size, so a batch of small matrices allocates once.
pub struct Eigh {
    n: usize,
    b: Vec<C64>,
    u: Vec<C64>,
    p: Vec<C64>,
    e: Vec<f64>,
    /// The reflectors `(u, beta)` of the last reduction, kept only by [`Eigh::top`].
    hv: Vec<C64>,
    hb: Vec<f64>,
}

#[path = "eigh_top.rs"]
mod top;
#[cfg(test)]
pub(super) use top::MGS;
pub use top::keep_threshold;

impl Eigh {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            b: vec![C64::default(); n * n],
            u: vec![C64::default(); n],
            p: vec![C64::default(); n],
            e: vec![0.0; n],
            hv: Vec::new(),
            hb: Vec::new(),
        }
    }

    /// Eigenvalues of the `n x n` row-major Hermitian `a` into `w` (ascending) and the
    /// eigenvectors into the columns of `v` (row-major `n x n`). Non-finite input raises.
    pub fn run(&mut self, a: &[C64], w: &mut [f64], v: &mut [C64]) -> Result<()> {
        let n = self.n;
        if a.len() != n * n || w.len() != n || v.len() != n * n {
            return Err(Error::Value(format!(
                "eigh of {n}x{n}: a {}, w {}, v {} elements",
                a.len(),
                w.len(),
                v.len()
            )));
        }
        self.load(a)?;
        v.fill(C64::default());
        for i in 0..n {
            v[i * n + i] = C64::new(1.0, 0.0);
        }
        self.tridiagonalise(Some(v));
        for i in 0..n {
            w[i] = self.b[i * n + i].re;
        }
        // D = diag(phase), d_{k+1} = d_k s_k / |s_k|, so (QD)^H A (QD) has real off-diagonal |s_k|.
        let mut d = C64::new(1.0, 0.0);
        for k in 0..n.saturating_sub(1) {
            let s = self.b[(k + 1) * n + k];
            let r = crate::kernels::math::exact::cabs(s);
            self.e[k] = r;
            if r > 0.0 {
                d *= s / r;
            }
            for row in v.chunks_exact_mut(n) {
                row[k + 1] *= d;
            }
        }
        if n > 0 {
            self.e[n - 1] = 0.0;
        }
        tql2(w, &mut self.e, v, n)?;
        sort(w, v, n);
        Ok(())
    }

    /// The full Hermitian matrix from the lower triangle of `a`; non-finite input raises.
    fn load(&mut self, a: &[C64]) -> Result<()> {
        let n = self.n;
        for i in 0..n {
            for j in 0..=i {
                let x = a[i * n + j];
                if !(x.re.is_finite() && x.im.is_finite()) {
                    return Err(Error::Value(
                        "eigh: the matrix holds a non-finite value".into(),
                    ));
                }
                self.b[i * n + j] = x;
                self.b[j * n + i] = x.conj();
            }
            self.b[i * n + i].im = 0.0;
        }
        Ok(())
    }

    /// Householder reduction of `b`; the reflectors are applied to the rows of `q` when given,
    /// else recorded in `hv`/`hb` (sized by the caller).
    fn tridiagonalise(&mut self, mut q: Option<&mut [C64]>) {
        let n = self.n;
        for k in 0..n.saturating_sub(2) {
            let m = n - k - 1;
            let scale = (k + 1..n).fold(0f64, |s, i| {
                s.max(crate::kernels::math::exact::cabs(self.b[i * n + k]))
            });
            if scale == 0.0 {
                if q.is_none() {
                    self.hb[k] = 0.0;
                }
                continue;
            }
            let mut r2 = 0.0;
            for (t, i) in (k + 1..n).enumerate() {
                self.u[t] = self.b[i * n + k];
                r2 += (self.u[t] / scale).norm_sqr();
            }
            let r = scale * r2.sqrt();
            let alpha = self.u[0];
            let abs_alpha = crate::kernels::math::exact::cabs(alpha);
            let phi = if abs_alpha > 0.0 {
                alpha / abs_alpha
            } else {
                C64::new(1.0, 0.0)
            };
            self.u[0] = alpha + phi * r;
            let mut denom = r * (r + abs_alpha);
            if denom < f64::MIN_POSITIVE {
                // A column of residue far below the matrix (an exactly replicated input) underflows
                // here and beta overflows; `I - beta u u^H` is unchanged by u / scale, beta * scale^2.
                self.u[..m].iter_mut().for_each(|x| *x /= scale);
                denom = (r / scale) * (r / scale + abs_alpha / scale);
            }
            let beta = 1.0 / denom;
            let u = &self.u[..m];
            for i in 0..m {
                let row = &self.b[(k + 1 + i) * n + k + 1..(k + 1 + i) * n + n];
                self.p[i] = beta * row.iter().zip(u).map(|(x, y)| x * y).sum::<C64>();
            }
            let up: f64 = u
                .iter()
                .zip(&self.p[..m])
                .map(|(a, b)| (a.conj() * b).re)
                .sum();
            let h = 0.5 * beta * up;
            for i in 0..m {
                self.p[i] -= h * u[i];
            }
            for i in 0..m {
                let (ui, pi) = (u[i], self.p[i]);
                let row = &mut self.b[(k + 1 + i) * n + k + 1..(k + 1 + i) * n + n];
                for (j, x) in row.iter_mut().enumerate() {
                    *x -= ui * self.p[j].conj() + pi * u[j].conj();
                }
            }
            self.b[(k + 1) * n + k] = -phi * r;
            self.b[k * n + k + 1] = (-phi * r).conj();
            for i in k + 2..n {
                self.b[i * n + k] = C64::default();
                self.b[k * n + i] = C64::default();
            }
            match q.as_deref_mut() {
                Some(q) => {
                    for row in q.chunks_exact_mut(n) {
                        let t: C64 =
                            row[k + 1..].iter().zip(u).map(|(x, y)| x * y).sum::<C64>() * beta;
                        for (x, y) in row[k + 1..].iter_mut().zip(u) {
                            *x -= t * y.conj();
                        }
                    }
                }
                None => {
                    self.hv[k * n..k * n + m].copy_from_slice(u);
                    self.hb[k] = beta;
                }
            }
        }
    }
}

/// Implicit QL on the tridiagonal `(d, e)` (`e[i]` couples `i` and `i + 1`), rotating the
/// columns of `v`. JAMA `tql2`, without the final sort.
fn tql2(d: &mut [f64], e: &mut [f64], v: &mut [C64], n: usize) -> Result<()> {
    let (mut f, mut tst1) = (0f64, 0f64);
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 60 {
                    return Err(Error::Value("eigh: QL iteration did not converge".into()));
                }
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = crate::kernels::math::Real::hypot(p, 1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let h = g - d[l];
                for x in d.iter_mut().skip(l + 2) {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1f64, 1f64, 1f64);
                let el1 = e[l + 1];
                let (mut s, mut s2) = (0f64, 0f64);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    let h = c * p;
                    r = crate::kernels::math::Real::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for row in v.chunks_exact_mut(n) {
                        let hv = row[i + 1];
                        row[i + 1] = row[i] * s + hv * c;
                        row[i] = row[i] * c - hv * s;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    Ok(())
}

/// Ascending eigenvalues, columns of `v` moved with them (a selection sort keeps equal ones in order).
fn sort(d: &mut [f64], v: &mut [C64], n: usize) {
    for i in 0..n {
        let k = (i..n).fold(i, |k, j| if d[j] < d[k] { j } else { k });
        if k != i {
            d.swap(i, k);
            for row in v.chunks_exact_mut(n) {
                row.swap(i, k);
            }
        }
    }
}

/// Rotates column `j` of `v` so its first component above `tiny * max|v_j|` is real and
/// positive (the convention of `kernels::linalg`; a zero column is left alone).
pub fn fix_phase(v: &mut [C64], n: usize, j: usize, tiny: f64) {
    let big = (0..n).fold(0f64, |m, i| {
        m.max(crate::kernels::math::exact::cabs(v[i * n + j]))
    });
    if let Some(i) =
        (0..n).find(|&i| crate::kernels::math::exact::cabs_gt(v[i * n + j], tiny * big))
    {
        let z = v[i * n + j];
        let rot = z.conj() / crate::kernels::math::exact::cabs(z);
        for row in v.chunks_exact_mut(n) {
            row[j] *= rot;
        }
    }
}
