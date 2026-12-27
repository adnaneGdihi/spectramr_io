//! Small dense matrices of affine maps: the last row is `[0 .. 0 1]`.

/// Water and the solutes of three components each, the bound pool and the constant.
pub const MAX_N: usize = 3 * (super::MAX_SOLUTES + 1) + 2;

#[derive(Clone, Copy)]
pub struct Mat {
    pub n: usize,
    /// Row by row, `n` values each.
    a: [f64; MAX_N * MAX_N],
}

/// `1 / k!`.
const TAYLOR: [f64; 13] = {
    let mut c = [1.0; 13];
    let mut k = 1;
    while k < 13 {
        c[k] = c[k - 1] / k as f64;
        k += 1;
    }
    c
};

impl Mat {
    pub fn zero(n: usize) -> Self {
        Mat {
            n,
            a: [0.0; MAX_N * MAX_N],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut out = Self::zero(n);
        (0..n).for_each(|i| out.set(i, i, 1.0));
        out
    }

    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }

    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }

    /// `self b`: `b` acts first.
    pub fn times(&self, b: &Mat) -> Mat {
        let n = self.n;
        let mut out = Mat::zero(n);
        for i in 0..n {
            let row = &mut out.a[i * n..(i + 1) * n];
            for k in 0..n {
                let v = self.a[i * n + k];
                // The pools meet in water alone, so generators and their low powers are sparse.
                if v == 0.0 {
                    continue;
                }
                for (o, w) in row.iter_mut().zip(&b.a[k * n..(k + 1) * n]) {
                    *o += v * w;
                }
            }
        }
        out
    }

    /// `x self + y I + sum c_i M_i`.
    fn poly(&self, x: f64, y: f64, terms: [(f64, &Mat); 3]) -> Mat {
        let mut out = Mat::zero(self.n);
        for (i, o) in out.a[..self.n * self.n].iter_mut().enumerate() {
            *o = x * self.a[i] + terms.iter().map(|(c, m)| c * m.a[i]).sum::<f64>();
        }
        (0..self.n).for_each(|i| out.add(i, i, y));
        out
    }

    /// `exp(self t)`: Taylor to order 12 on a norm of at most 1/2, then squarings.
    pub fn exp(&self, t: f64) -> Mat {
        let n = self.n;
        let row = |i: usize| {
            self.a[i * n..(i + 1) * n]
                .iter()
                .map(|v| v.abs())
                .sum::<f64>()
        };
        let norm = (0..n).map(row).fold(0.0, f64::max) * t;
        let mut squarings = 0;
        let mut scale = t;
        while norm * (scale / t) > 0.5 && t > 0.0 {
            scale *= 0.5;
            squarings += 1;
        }
        let mut a = *self;
        a.a.iter_mut().for_each(|v| *v *= scale);
        let a2 = a.times(&a);
        let a3 = a2.times(&a);
        let a4 = a2.times(&a2);
        let c = &TAYLOR;
        let high = a.poly(c[9], c[8], [(c[10], &a2), (c[11], &a3), (c[12], &a4)]);
        let mid = high.times(&a4);
        let mid = a.poly(c[5], c[4], [(c[6], &a2), (c[7], &a3), (1.0, &mid)]);
        let low = mid.times(&a4);
        let mut out = a.poly(c[1], c[0], [(c[2], &a2), (c[3], &a3), (1.0, &low)]);
        for _ in 0..squarings {
            out = out.times(&out);
        }
        out
    }

    /// `self^k`.
    pub fn power(&self, mut k: usize) -> Mat {
        let (mut out, mut base) = (Mat::identity(self.n), *self);
        while k > 0 {
            if k & 1 == 1 {
                out = base.times(&out);
            }
            k >>= 1;
            if k > 0 {
                base = base.times(&base);
            }
        }
        out
    }

    /// The vector `v` (constant last) with `self v = v`: Gaussian elimination, partial pivoting.
    pub fn fixed_point(&self) -> [f64; MAX_N] {
        let m = self.n - 1;
        let mut a = *self;
        for i in 0..m {
            for j in 0..m {
                a.set(i, j, f64::from(u8::from(i == j)) - self.at(i, j));
            }
        }
        for c in 0..m {
            let mut p = c;
            for i in c + 1..m {
                if a.at(i, c).abs() > a.at(p, c).abs() {
                    p = i;
                }
            }
            for j in 0..=m {
                let (x, y) = (a.at(c, j), a.at(p, j));
                a.set(c, j, y);
                a.set(p, j, x);
            }
            for i in c + 1..m {
                let f = a.at(i, c) / a.at(c, c);
                for j in c..=m {
                    a.add(i, j, -f * a.at(c, j));
                }
            }
        }
        let mut v = [0.0; MAX_N];
        v[m] = 1.0;
        for i in (0..m).rev() {
            let rest: f64 = (i + 1..m).map(|j| a.at(i, j) * v[j]).sum();
            v[i] = (a.at(i, m) - rest) / a.at(i, i);
        }
        v
    }

    /// `self v`.
    pub fn on(&self, v: &[f64; MAX_N]) -> [f64; MAX_N] {
        let mut out = [0.0; MAX_N];
        for (i, o) in out[..self.n].iter_mut().enumerate() {
            *o = (0..self.n).map(|j| self.at(i, j) * v[j]).sum();
        }
        out
    }
}
