//! Eigenvalues and eigenvectors of a small general complex matrix: Householder reduction to
//! Hessenberg form, QR steps with a Wilkinson shift to the Schur form, back substitution. All in
//! complex128, sequential, so the result does not depend on a thread count.

use super::eigh::C64;
use crate::core::error::{Error, Result};

/// QR steps allowed per eigenvalue.
const STEPS: usize = 60;

/// `w` and the unit eigenvectors, the columns of the row-major `v`, of the row-major `n x n` `a`,
/// in no stated order. A defective matrix gives nearly parallel columns, not an error.
pub fn eig(a: &[C64], n: usize, w: &mut [C64], v: &mut [C64]) -> Result<()> {
    if a.len() != n * n || w.len() != n || v.len() != n * n {
        return Err(Error::Value(format!("eig: buffers do not fit n = {n}")));
    }
    if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::Value("eig: non-finite input".into()));
    }
    let mut h = a.to_vec();
    let mut q = vec![C64::default(); n * n];
    (0..n).for_each(|i| q[i * n + i] = C64::new(1.0, 0.0));
    hessenberg(&mut h, &mut q, n);
    schur(&mut h, &mut q, n)?;
    (0..n).for_each(|i| w[i] = h[i * n + i]);
    vectors(&h, &q, n, v);
    Ok(())
}

/// `h <- P^H h P` upper Hessenberg, `q <- q P`.
fn hessenberg(h: &mut [C64], q: &mut [C64], n: usize) {
    let mut u = vec![C64::default(); n];
    for k in 0..n.saturating_sub(2) {
        let norm = (k + 1..n)
            .map(|i| h[i * n + k].norm_sqr())
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 {
            continue;
        }
        let first = h[(k + 1) * n + k];
        let phase = if first.norm() == 0.0 {
            C64::new(1.0, 0.0)
        } else {
            first / first.norm()
        };
        (k + 1..n).for_each(|i| u[i] = h[i * n + k]);
        u[k + 1] += phase * norm;
        // beta = 2 / u^H u
        let beta = 1.0 / (norm * (norm + first.norm()));
        for c in 0..n {
            let s: C64 = (k + 1..n).map(|i| u[i].conj() * h[i * n + c]).sum::<C64>() * beta;
            (k + 1..n).for_each(|i| h[i * n + c] -= u[i] * s);
        }
        for m in [&mut *h, &mut *q] {
            for row in m.chunks_mut(n) {
                let s: C64 = (k + 1..n).map(|i| row[i] * u[i]).sum::<C64>() * beta;
                (k + 1..n).for_each(|i| row[i] -= s * u[i].conj());
            }
        }
        (k + 2..n).for_each(|i| h[i * n + k] = C64::default());
    }
}

/// The eigenvalue of the trailing 2x2 block of `h[..=m]` closer to its last entry.
fn shift(h: &[C64], n: usize, m: usize) -> C64 {
    let (a, b) = (h[(m - 1) * n + m - 1], h[(m - 1) * n + m]);
    let (c, d) = (h[m * n + m - 1], h[m * n + m]);
    let half = (a - d) * 0.5;
    let root = (half * half + b * c).sqrt();
    let sum = if (half.conj() * root).re >= 0.0 {
        half + root
    } else {
        half - root
    };
    if sum.norm() == 0.0 {
        d
    } else {
        d - b * c / sum
    }
}

/// Shifted QR steps on the Hessenberg `h` until it is upper triangular.
fn schur(h: &mut [C64], q: &mut [C64], n: usize) -> Result<()> {
    let scale = h.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut rot = vec![(0.0, C64::default()); n];
    let (mut m, mut step) = (n.saturating_sub(1), 0);
    while m > 0 {
        let mut low = m;
        while low > 0 {
            let near = h[(low - 1) * n + low - 1].norm() + h[low * n + low].norm();
            let near = if near == 0.0 { scale } else { near };
            if h[low * n + low - 1].norm() <= f64::EPSILON * near {
                h[low * n + low - 1] = C64::default();
                break;
            }
            low -= 1;
        }
        if low == m {
            m -= 1;
            step = 0;
            continue;
        }
        step += 1;
        if step > STEPS {
            return Err(Error::Value("eig: the QR steps did not converge".into()));
        }
        // An exceptional shift breaks a cycle of the Wilkinson one.
        let mu = if step % 20 == 0 {
            h[m * n + m] + C64::new(h[m * n + m - 1].norm(), 0.0)
        } else {
            shift(h, n, m)
        };
        (low..=m).for_each(|i| h[i * n + i] -= mu);
        for k in low..m {
            let (x, y) = (h[k * n + k], h[(k + 1) * n + k]);
            let r = x.norm().hypot(y.norm());
            let (c, s) = if x.norm() == 0.0 {
                (0.0, C64::new(1.0, 0.0))
            } else {
                (x.norm() / r, x / x.norm() * y.conj() / r)
            };
            rot[k] = (c, s);
            for j in k..n {
                let (top, bot) = (h[k * n + j], h[(k + 1) * n + j]);
                h[k * n + j] = top * c + s * bot;
                h[(k + 1) * n + j] = bot * c - s.conj() * top;
            }
        }
        for k in low..m {
            let (c, s) = rot[k];
            let turn = |row: &mut [C64]| {
                let (left, right) = (row[k], row[k + 1]);
                row[k] = left * c + right * s.conj();
                row[k + 1] = right * c - left * s;
            };
            h.chunks_mut(n).take(k + 2).for_each(turn);
            q.chunks_mut(n).for_each(turn);
        }
        (low..=m).for_each(|i| h[i * n + i] += mu);
    }
    Ok(())
}

/// The eigenvectors of the triangular `t`, turned back by `q`.
fn vectors(t: &[C64], q: &[C64], n: usize, v: &mut [C64]) {
    // Complex division squares the divisor: the floor keeps that square a normal number.
    let size = t.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let tiny = (f64::EPSILON * size).max(1e-150);
    let mut x = vec![C64::default(); n];
    for j in 0..n {
        x.fill(C64::default());
        x[j] = C64::new(1.0, 0.0);
        for i in (0..j).rev() {
            let s: C64 = (i + 1..=j).map(|k| t[i * n + k] * x[k]).sum();
            let mut d = t[j * n + j] - t[i * n + i];
            if d.norm() < tiny {
                d = C64::new(tiny, 0.0);
            }
            x[i] = s / d;
            // Keeps the growth of a near-defective block inside the float range.
            let big = x[i].norm();
            if big > 1e100 {
                x.iter_mut().for_each(|z| *z /= big);
            }
        }
        let col: Vec<C64> = (0..n)
            .map(|r| (0..=j).map(|k| q[r * n + k] * x[k]).sum())
            .collect();
        let norm = col.iter().map(|z: &C64| z.norm_sqr()).sum::<f64>().sqrt();
        (0..n).for_each(|r| v[r * n + j] = col[r] / norm);
    }
}
