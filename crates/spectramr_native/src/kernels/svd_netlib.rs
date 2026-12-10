//! The netlib BLAS level-1 routines `dsvdc` calls (`kernels/svd.rs`), on 1-based 4x4 arrays whose
//! row and column 0 are unused, as f2c leaves the Fortran: `dnrm2` with scaling, `drotg`,
//! `drot`, and `ddot`/`daxpy` over one column range.

pub type A4 = [[f64; 4]; 4];

pub fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 { a.abs() } else { -a.abs() }
}

pub fn nrm2(v: &[f64]) -> f64 {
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
pub fn rotg(da: f64, db: f64) -> (f64, f64, f64, f64) {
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

pub fn rot(a: &mut A4, j1: usize, j2: usize, c: f64, s: f64) {
    for row in a.iter_mut().skip(1) {
        let t = c * row[j1] + s * row[j2];
        row[j2] = c * row[j2] - s * row[j1];
        row[j1] = t;
    }
}

pub fn dot(a: &A4, j1: usize, b: &A4, j2: usize, from: usize) -> f64 {
    (from..4).fold(0.0, |t, i| t + a[i][j1] * b[i][j2])
}

/// `daxpy` within one matrix: column `j2 += t * column j1`, rows `from..=3`.
pub fn axpy(a: &mut A4, t: f64, j1: usize, j2: usize, from: usize) {
    if t != 0.0 {
        for row in a.iter_mut().skip(from) {
            row[j2] += t * row[j1];
        }
    }
}
