//! ITK's 3x3 inverse, `itk::Matrix::GetInverse`: vnl's 3x3 determinant test, then
//! `vnl_svd<double>::pinverse()` over LINPACK `dsvdc` (job 21) as f2c translated it in
//! `v3p/netlib/linpack/dsvdc.c`, with the netlib BLAS it calls (`dnrm2` with scaling, `drotg`,
//! `drot`; `ddot`, `daxpy`, `dscal` inline, their unrolled paths unreachable at length 3).
//! Statement order follows the C, so the physical-to-index matrix is bitwise ITK's, which decides
//! nearest-neighbour ties on oblique grids. Arrays are 1-based `[row][col]`, as in the Fortran.

use super::super::super::core::error::{Error, Result};
use super::grid::M3;

type A4 = [[f64; 4]; 4];

fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 { a.abs() } else { -a.abs() }
}

fn nrm2(v: &[f64]) -> f64 {
    match v.len() {
        0 => 0.0,
        1 => v[0].abs(),
        _ => {
            let (mut scale, mut ssq) = (0.0f64, 1.0f64);
            for &x in v.iter().filter(|x| **x != 0.0) {
                let ax = x.abs();
                if scale < ax {
                    let d = scale / ax;
                    ssq = ssq * (d * d) + 1.0;
                    scale = ax;
                } else {
                    let d = ax / scale;
                    ssq += d * d;
                }
            }
            scale * ssq.sqrt()
        }
    }
}

/// `drotg(da, db, c, s)`: returns `(r, z, c, s)`.
fn rotg(da: f64, db: f64) -> (f64, f64, f64, f64) {
    let roe = if da.abs() > db.abs() { da } else { db };
    let scale = da.abs() + db.abs();
    if scale == 0.0 {
        return (0.0, 0.0, 1.0, 0.0);
    }
    let (d1, d2) = (da / scale, db / scale);
    let r = sign(1.0, roe) * (scale * (d1 * d1 + d2 * d2).sqrt());
    let (c, s) = (da / r, db / r);
    let mut z = 1.0;
    if da.abs() > db.abs() {
        z = s;
    }
    if db.abs() >= da.abs() && c != 0.0 {
        z = 1.0 / c;
    }
    (r, z, c, s)
}

fn rot(a: &mut A4, j1: usize, j2: usize, c: f64, s: f64) {
    for row in a.iter_mut().skip(1) {
        let t = c * row[j1] + s * row[j2];
        row[j2] = c * row[j2] - s * row[j1];
        row[j1] = t;
    }
}

fn dot(a: &A4, j1: usize, b: &A4, j2: usize, from: usize) -> f64 {
    (from..4).fold(0.0, |t, i| t + a[i][j1] * b[i][j2])
}

/// `daxpy` within one matrix: column `j2 += t * column j1`, rows `from..=3`.
fn axpy(a: &mut A4, t: f64, j1: usize, j2: usize, from: usize) {
    if t != 0.0 {
        for row in a.iter_mut().skip(from) {
            row[j2] += t * row[j1];
        }
    }
}

/// `dsvdc(x, 3, 3, 3, s, e, u, 3, v, 3, work, 21, info)`: singular values, U and V.
fn dsvdc(m: &M3) -> Result<([f64; 4], A4, A4)> {
    let (mut x, mut u, mut v) = ([[0.0; 4]; 4], [[0.0; 4]; 4], [[0.0; 4]; 4]);
    for i in 0..3 {
        x[i + 1][1..].copy_from_slice(&m[i]);
    }
    let (mut s, mut e, mut work) = ([0.0f64; 5], [0.0f64; 5], [0.0f64; 5]);
    let (n, p, nct, nrt) = (3usize, 3usize, 2usize, 1usize);
    for l in 1..=nct.max(nrt) {
        let lp1 = l + 1;
        if l <= nct {
            let col: Vec<f64> = (l..=n).map(|i| x[i][l]).collect();
            s[l] = nrm2(&col);
            if s[l] != 0.0 {
                if x[l][l] != 0.0 {
                    s[l] = sign(s[l], x[l][l]);
                }
                let d = 1.0 / s[l];
                for row in x.iter_mut().skip(l) {
                    row[l] *= d;
                }
                x[l][l] += 1.0;
            }
            s[l] = -s[l];
        }
        for j in lp1..=p {
            if l <= nct && s[l] != 0.0 {
                let t = -dot(&x, l, &x, j, l) / x[l][l];
                axpy(&mut x, t, l, j, l);
            }
            e[j] = x[l][j];
        }
        if l <= nct {
            for i in l..=n {
                u[i][l] = x[i][l];
            }
        }
        if l <= nrt {
            e[l] = nrm2(&e[lp1..=p]);
            if e[l] != 0.0 {
                if e[lp1] != 0.0 {
                    e[l] = sign(e[l], e[lp1]);
                }
                let d = 1.0 / e[l];
                for ei in &mut e[lp1..=p] {
                    *ei *= d;
                }
                e[lp1] += 1.0;
            }
            e[l] = -e[l];
            if lp1 <= n && e[l] != 0.0 {
                work[lp1..=n].fill(0.0);
                for j in lp1..=p {
                    if e[j] != 0.0 {
                        for i in lp1..=n {
                            work[i] += e[j] * x[i][j];
                        }
                    }
                }
                for j in lp1..=p {
                    let d = -e[j] / e[lp1];
                    if d != 0.0 {
                        for i in lp1..=n {
                            x[i][j] += d * work[i];
                        }
                    }
                }
            }
            for i in lp1..=p {
                v[i][l] = e[i];
            }
        }
    }
    let mut m = p.min(n + 1);
    s[nct + 1] = x[nct + 1][nct + 1];
    e[nrt + 1] = x[nrt + 1][m];
    e[m] = 0.0;
    u[3][3] = 1.0;
    for l in (1..=nct).rev() {
        if s[l] != 0.0 {
            for j in l + 1..=n {
                let t = -dot(&u, l, &u, j, l) / u[l][l];
                axpy(&mut u, t, l, j, l);
            }
            for row in u.iter_mut().skip(l) {
                row[l] *= -1.0;
            }
            u[l][l] += 1.0;
            for row in u.iter_mut().take(l).skip(1) {
                row[l] = 0.0;
            }
        } else {
            for row in u.iter_mut().skip(1) {
                row[l] = 0.0;
            }
            u[l][l] = 1.0;
        }
    }
    for l in (1..=p).rev() {
        if l <= nrt && e[l] != 0.0 {
            for j in l + 1..=p {
                let t = -dot(&v, l, &v, j, l + 1) / v[l + 1][l];
                axpy(&mut v, t, l, j, l + 1);
            }
        }
        for row in v.iter_mut().skip(1) {
            row[l] = 0.0;
        }
        v[l][l] = 1.0;
    }
    let (mm, mut iter) = (m, 0);
    while m != 0 {
        if iter >= 1000 {
            return Err(Error::Value(format!("dsvdc did not converge ({m})")));
        }
        let mut l = 0;
        for ll in 1..=m {
            l = m - ll;
            if l == 0 {
                break;
            }
            let test = s[l].abs() + s[l + 1].abs();
            if test + e[l].abs() == test {
                e[l] = 0.0;
                break;
            }
        }
        let kase = if l == m - 1 {
            4
        } else {
            let mut ls = l;
            for lls in l + 1..=m + 1 {
                ls = m - lls + l + 1;
                if ls == l {
                    break;
                }
                let mut test = 0.0;
                if ls != m {
                    test += e[ls].abs();
                }
                if ls != l + 1 {
                    test += e[ls - 1].abs();
                }
                if test + s[ls].abs() == test {
                    s[ls] = 0.0;
                    break;
                }
            }
            if ls == l {
                3
            } else if ls == m {
                1
            } else {
                l = ls;
                2
            }
        };
        l += 1;
        match kase {
            1 => {
                let mut f = e[m - 1];
                e[m - 1] = 0.0;
                for k in (l..m).rev() {
                    let (r, z, cs, sn) = rotg(s[k], f);
                    (s[k], f) = (r, z);
                    if k != l {
                        f = -sn * e[k - 1];
                        e[k - 1] *= cs;
                    }
                    rot(&mut v, k, m, cs, sn);
                }
            }
            2 => {
                let mut f = e[l - 1];
                e[l - 1] = 0.0;
                for k in l..=m {
                    let (r, _, cs, sn) = rotg(s[k], f);
                    s[k] = r;
                    f = -sn * e[k];
                    e[k] *= cs;
                    rot(&mut u, k, l - 1, cs, sn);
                }
            }
            3 => {
                let scale = [s[m - 1], e[m - 1], s[l], e[l]]
                    .iter()
                    .fold(s[m].abs(), |a, b| a.max(b.abs()));
                let (sm, smm1, emm1) = (s[m] / scale, s[m - 1] / scale, e[m - 1] / scale);
                let (sl, el) = (s[l] / scale, e[l] / scale);
                let b = ((smm1 + sm) * (smm1 - sm) + emm1 * emm1) / 2.0;
                let c = (sm * emm1) * (sm * emm1);
                let mut shift = 0.0;
                if !(b == 0.0 && c == 0.0) {
                    shift = (b * b + c).sqrt();
                    if b < 0.0 {
                        shift = -shift;
                    }
                    shift = c / (b + shift);
                }
                let (mut f, mut g) = ((sl + sm) * (sl - sm) + shift, sl * el);
                for k in l..m {
                    let (r, _, cs, sn) = rotg(f, g);
                    if k != l {
                        e[k - 1] = r;
                    }
                    f = cs * s[k] + sn * e[k];
                    e[k] = cs * e[k] - sn * s[k];
                    g = sn * s[k + 1];
                    s[k + 1] *= cs;
                    rot(&mut v, k, k + 1, cs, sn);
                    let (r, _, cs, sn) = rotg(f, g);
                    s[k] = r;
                    f = cs * e[k] + sn * s[k + 1];
                    s[k + 1] = -sn * e[k] + cs * s[k + 1];
                    g = sn * e[k + 1];
                    e[k + 1] *= cs;
                    if k < n {
                        rot(&mut u, k, k + 1, cs, sn);
                    }
                }
                e[m - 1] = f;
                iter += 1;
            }
            _ => {
                if s[l] < 0.0 {
                    s[l] = -s[l];
                    for row in v.iter_mut().skip(1) {
                        row[l] *= -1.0;
                    }
                }
                while l != mm && s[l] < s[l + 1] {
                    s.swap(l, l + 1);
                    for a in [&mut v, &mut u] {
                        for row in a.iter_mut().skip(1) {
                            row.swap(l, l + 1);
                        }
                    }
                    l += 1;
                }
                iter = 0;
                m -= 1;
            }
        }
    }
    Ok(([0.0, s[1].abs(), s[2].abs(), s[3].abs()], u, v))
}

/// `itk::Matrix<double, 3, 3>::GetInverse()`.
pub fn inverse(m: &M3) -> Result<M3> {
    let [r0, r1, r2] = m;
    let det = r0[0] * r1[1] * r2[2] - r0[0] * r2[1] * r1[2] - r1[0] * r0[1] * r2[2]
        + r1[0] * r2[1] * r0[2]
        + r2[0] * r0[1] * r1[2]
        - r2[0] * r1[1] * r0[2];
    if det == 0.0 || !m.iter().flatten().all(|v| v.is_finite()) {
        return Err(Error::Value("Singular matrix. Determinant is 0.".into()));
    }
    let (w, u, v) = dsvdc(m)?;
    let winv = w.map(|wk| if wk.abs() <= 0.0 { 0.0 } else { 1.0 / wk });
    // `V * diag(Winverse) * U^T` as two vnl_matrix products, each sum starting from +0.
    let mut a = [[0.0; 3]; 3];
    for (i, row) in a.iter_mut().enumerate() {
        for (k, ak) in row.iter_mut().enumerate() {
            *ak = (0..3).fold(0.0, |t, j| {
                t + v[i + 1][j + 1] * if j == k { winv[j + 1] } else { 0.0 }
            });
        }
    }
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (k, o) in row.iter_mut().enumerate() {
            *o = (0..3).fold(0.0, |t, j| t + a[i][j] * u[k + 1][j + 1]);
        }
    }
    Ok(out)
}
