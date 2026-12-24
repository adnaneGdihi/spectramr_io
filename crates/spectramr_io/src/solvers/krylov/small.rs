//! The small complex128 problems of the Krylov methods, one per item; `krylov.cu` computes the same.

use num_complex::Complex;

type C64 = Complex<f64>;

/// The complex number `i` of a list stored as pairs.
pub fn at(v: &[f64], i: usize) -> C64 {
    C64::new(v[2 * i], v[2 * i + 1])
}

fn put(v: &mut [f64], i: usize, z: C64) {
    (v[2 * i], v[2 * i + 1]) = (z.re, z.im);
}

/// The place of an entry of the `(m + 1, m)` Hessenberg matrix, column after column.
pub struct Entry(pub usize);

impl Entry {
    pub fn at(&self, row: usize, column: usize) -> usize {
        2 * (column * (self.0 + 1) + row)
    }
}

/// `|R_kk|` below this share of the largest is no pivot.
const PIVOT: f64 = 1e-14;

/// `y = argmin ||beta e_1 - H y||` for the Hessenberg `H` of `m` columns with real entries below
/// the diagonal, by Givens rotations; 0 unless `active`. `h` is overwritten, and `y` holds
/// `m + 1` numbers.
pub fn solve(m: usize, beta: f64, active: bool, h: &mut [f64], y: &mut [f64]) {
    y.fill(0.0);
    if !active {
        return;
    }
    let e = |row: usize, column: usize| Entry(m).at(row, column) / 2;
    y[0] = beta;
    let mut top = 0.0f64;
    for k in 0..m {
        // The rotation of column i is kept in the two entries below its diagonal, s then c.
        for i in 0..k {
            let (a, b, s) = (at(h, e(i, k)), at(h, e(i + 1, k)), at(h, e(i + 1, i)));
            let c = at(h, e(i + 2, i)).re;
            put(h, e(i, k), a * c + s * b);
            put(h, e(i + 1, k), b * c - s.conj() * a);
        }
        let (a, b) = (at(h, e(k, k)), at(h, e(k + 1, k)).re);
        let (size, r) = (a.norm(), (a.norm_sqr() + b * b).sqrt());
        let unit = if size > 0.0 {
            a / size
        } else {
            C64::new(1.0, 0.0)
        };
        let (c, s) = if r > 0.0 {
            (size / r, unit * (b / r))
        } else {
            (1.0, C64::new(0.0, 0.0))
        };
        put(h, e(k, k), unit * r);
        put(h, e(k + 1, k), s);
        if k + 2 <= m {
            put(h, e(k + 2, k), C64::new(c, 0.0));
        }
        top = top.max(r);
        let g = at(y, k);
        put(y, k + 1, -s.conj() * g);
        put(y, k, g * c);
    }
    for k in (0..m).rev() {
        let mut g = at(y, k);
        for j in k + 1..m {
            g -= at(h, e(k, j)) * at(y, j);
        }
        let d = at(h, e(k, k));
        let v = if d.norm_sqr() > (PIVOT * top) * (PIVOT * top) {
            g * d.conj() / d.norm_sqr()
        } else {
            C64::new(0.0, 0.0)
        };
        put(y, k, v);
    }
}
