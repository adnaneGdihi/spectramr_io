//! One slice's per-pixel null projectors and the sums the normal equations are built from.
//!
//! Pixel `q` of a slice has ESPIRiT's `C x C` matrix `M_q` (the 2-D DFT of the calibration
//! correlation `R`, row by row as `espirit.rs` forms it), whose eigenvectors with
//! `lambda >= eigen_threshold` span the signal subspace `V`; the null projector is
//! `P = I - V V^H` and `z = P y` with `y` the pixel's coil vector. A pixel with no such
//! eigenvector has `P = I` and is only counted: its normal-equation term is the diagonal
//! `I (x) I`, added once per block, and its right-hand side is `y y^H`.
//!
//! A partial is `[normal (C^4) | rhs (C^2) | identity count (1)]` in float64, the sum over one
//! block of rows in image order; the blocks are fixed by `C` and the slice, never by the thread
//! count, so the total is bitwise the same at every thread count.

use super::super::super::core::error::Result;
use super::super::super::kernels::linalg::{C64, Eigh};
use super::super::espirit_dft::{QB, RowDft};

/// Length of one partial for `c` coils.
pub fn partial_len(c: usize) -> usize {
    c.pow(4) + c * c + 1
}

fn twiddle(q: usize, n: usize, d: usize, off: isize) -> C64 {
    let t =
        -2.0 * std::f64::consts::PI * ((q as isize - (n / 2) as isize) * (d as isize - off)) as f64
            / n as f64;
    C64::new(t.cos(), t.sin())
}

/// `table[q * span + d] = tw(q, n, d)` for `d` in `0..2k-1`: the DFT weights of one axis of `n`.
pub fn twiddles(n: usize, kernel: usize) -> Vec<C64> {
    let (span, off) = (2 * kernel - 1, kernel as isize - 1);
    (0..n)
        .flat_map(|q| (0..span).map(move |d| twiddle(q, n, d, off)))
        .collect()
}

/// `M_q` of every pixel of one slice from its correlation `r` `(span, span, C, C)`.
pub struct Rows<'a> {
    r: &'a [C64],
    wx: Vec<C64>,
    span: usize,
    off: isize,
    h: usize,
    cc: usize,
}

impl<'a> Rows<'a> {
    pub fn new(r: &'a [C64], kernel: usize, (c, h, w): (usize, usize, usize)) -> Self {
        let (span, off) = (2 * kernel - 1, kernel as isize - 1);
        let wx = twiddles(w, kernel);
        Rows {
            r,
            wx,
            span,
            off,
            h,
            cc: c * c,
        }
    }

    /// `t[dx] = sum_dy tw(y, h, dy) R[dy, dx]` for image row `y`: `(span, C^2)`.
    pub fn row(&self, y: usize, t: &mut [C64]) {
        t.iter_mut().for_each(|z| *z = C64::default());
        for dy in 0..self.span {
            let f = twiddle(y, self.h, dy, self.off);
            let src = &self.r[dy * self.span * self.cc..][..self.span * self.cc];
            for (z, &rv) in t.iter_mut().zip(src) {
                *z += f * rv;
            }
        }
    }

    /// The matrices of columns `q0..q0 + n` of a row whose `t` is [`Rows::row`]'s.
    pub fn block(&self, dft: &RowDft, t: &[C64], q0: usize, out: &mut [C64]) -> Result<()> {
        let n = out.len() / self.cc;
        dft.apply(
            &self.wx[q0 * self.span..(q0 + n) * self.span],
            t,
            self.span,
            self.cc,
            out,
        )
    }

    pub fn t_len(&self) -> usize {
        self.span * self.cc
    }
}

/// Scratch of one run: the per-pixel eigensolver and projector.
pub struct Pixels {
    c: usize,
    threshold: f64,
    eigh: Eigh,
    lam: Vec<f64>,
    v: Vec<C64>,
    p: Vec<C64>,
    pc: Vec<C64>,
    z: Vec<C64>,
    pub mb: Vec<C64>,
}

impl Pixels {
    pub fn new(c: usize, threshold: f64) -> Self {
        Pixels {
            c,
            threshold,
            eigh: Eigh::new(c),
            lam: vec![0.0; c],
            v: vec![C64::default(); c * c],
            p: vec![C64::default(); c * c],
            pc: vec![C64::default(); c * c],
            z: vec![C64::default(); c],
            mb: vec![C64::default(); QB * c * c],
        }
    }

    /// Adds the pixel with matrix `m` (row-major, Hermitian) and coil vector `y` into `acc`.
    pub fn add(&mut self, m: &[C64], y: &[C64], acc: &mut [C64]) -> Result<()> {
        let c = self.c;
        self.eigh.run(m, &mut self.lam, &mut self.v)?;
        let first = self.lam.partition_point(|&l| l < self.threshold);
        let (normal, rest) = acc.split_at_mut(c.pow(4));
        let (rhs, count) = rest.split_at_mut(c * c);
        if first == c {
            for (i, &yi) in y.iter().enumerate() {
                for (k, &yk) in y.iter().enumerate() {
                    rhs[i * c + k] += yi * yk.conj();
                }
            }
            count[0].re += 1.0;
            return Ok(());
        }
        for i in 0..c {
            for j in 0..c {
                let signal: C64 = (first..c)
                    .map(|col| self.v[i * c + col] * self.v[j * c + col].conj())
                    .sum();
                self.p[i * c + j] = C64::new(f64::from(u8::from(i == j)), 0.0) - signal;
            }
        }
        for i in 0..c {
            self.z[i] = (0..c).map(|j| self.p[i * c + j] * y[j]).sum();
        }
        for (d, s) in self.pc.iter_mut().zip(&self.p) {
            *d = s.conj();
        }
        let cc = c * c;
        for (i, &zi) in self.z.iter().enumerate() {
            for (k, &zk) in self.z.iter().enumerate() {
                rhs[i * c + k] += zi * zk.conj();
            }
            for k in 0..c {
                let row = &mut normal[(i * c + k) * cc..][..cc];
                for j in 0..c {
                    let a = self.p[i * c + j];
                    for (o, &b) in row[j * c..][..c].iter_mut().zip(&self.pc[k * c..][..c]) {
                        *o += a * b;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Adds the identity pixels a total counted: `count` times `I (x) I`, the normal diagonal.
pub fn add_identity(total: &mut [C64], c: usize) {
    let count = total[c.pow(4) + c * c].re;
    for ik in 0..c * c {
        total[ik * c * c + ik].re += count;
    }
}
