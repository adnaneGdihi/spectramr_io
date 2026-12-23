//! One level of the filter bank along one axis. Down the columns, an output row is a mix of `T` input
//! rows. Along a row, the same mix runs over shifted copies of it: the even and the odd samples for
//! the analysis, the two bands with a wrapped border for the synthesis. So every filter is
//! [`mix`], contiguous loads into one register sum, for any instruction set.

use super::{Bank, C32, synth_at};
use crate::core::scoped_par::try_for_each_run;
use multiversion::multiversion;

pub(super) struct Level<'b> {
    pub bank: &'b Bank,
    pub rows: usize,
    pub cols: usize,
    /// Elements from one row of the plane to the next.
    pub stride: usize,
    pub inverse: bool,
}

impl Level<'_> {
    /// The filters along W when `across`, else along H, on the block of `src`, to `dst`.
    pub fn pass(&self, src: &[C32], dst: &mut [C32], across: bool, threads: usize) {
        let dst = &mut dst[..self.rows * self.stride];
        let done = try_for_each_run(dst, self.stride, threads, |first, run| {
            let mut buf = vec![C32::default(); 2 * self.border() + self.cols];
            for (k, out) in run.chunks_mut(self.stride).enumerate() {
                let (j, out) = (first + k, &mut out[..self.cols]);
                match (across, self.inverse) {
                    (false, _) => self.down(src, j, out),
                    (true, false) => {
                        self.analyse(&src[j * self.stride..][..self.cols], out, &mut buf)
                    }
                    (true, true) => {
                        self.synthesise(&src[j * self.stride..][..self.cols], out, &mut buf)
                    }
                }
            }
            Ok::<(), std::convert::Infallible>(())
        });
        let Ok(()) = done;
    }

    /// Half a row and the wrapped samples its filters reach.
    fn border(&self) -> usize {
        self.cols / 2 + self.bank.len() + 2
    }

    /// Row `j` of the level along H.
    fn down(&self, src: &[C32], j: usize, out: &mut [C32]) {
        let (b, rows, half, taps) = (self.bank, self.rows, self.rows / 2, self.bank.len());
        let row = |r: usize| &src[r * self.stride..][..self.cols];
        if self.inverse {
            let (t0, k) = synth_at(j, taps, half);
            let of = |i: usize| {
                let (s, t) = (i / 2, t0 + i / 2 * 2);
                let k = (k + half * taps - s) % half;
                if i.is_multiple_of(2) {
                    (row(k), b.low[t])
                } else {
                    (row(half + k), b.high[t])
                }
            };
            return mix(taps, of, out);
        }
        let f = if j < half { &b.low } else { &b.high };
        let at = 2 * (j % half) + rows * taps + 1 - taps / 2;
        mix(taps, |t| (row((at + t) % rows), f[t]), out);
    }

    /// A row's two bands. `buf` gets its even samples and then its odd ones, from the first the
    /// filters meet.
    fn analyse(&self, from: &[C32], to: &mut [C32], buf: &mut [C32]) {
        let (cols, half, taps) = (self.cols, self.cols / 2, self.bank.len());
        let need = half + taps / 2;
        let (even, odd) = buf[..2 * self.border()].split_at_mut(self.border());
        let lead = (cols * taps - (taps / 2 - 1)) % cols;
        // The row from `lead` on, pair by pair: a pair is contiguous when `lead` is even.
        let (mut at, mut k) = (lead, 0);
        while k < need {
            let run = ((cols - at) / 2).min(need - k);
            split(
                &from[at..at + 2 * run],
                &mut even[k..k + run],
                &mut odd[k..k + run],
            );
            (k, at) = (k + run, at + 2 * run);
            if k < need && at + 1 == cols {
                (even[k], odd[k]) = (from[at], from[0]);
                (k, at) = (k + 1, 1);
            }
            at %= cols;
        }
        let (even, odd) = (&even[..need], &odd[..need]);
        let of = |t: usize| {
            if t.is_multiple_of(2) {
                &even[t / 2..]
            } else {
                &odd[t / 2..]
            }
        };
        let (lo, hi) = to.split_at_mut(half);
        mix(taps, |t| (of(t), self.bank.low[t]), lo);
        mix(taps, |t| (of(t), self.bank.high[t]), hi);
    }

    /// A row from its two bands, its even samples and its odd ones apart.
    fn synthesise(&self, from: &[C32], to: &mut [C32], buf: &mut [C32]) {
        let (half, taps) = (self.cols / 2, self.bank.len());
        let (bands, halves) = buf.split_at_mut(2 * self.border());
        let (low, high) = bands.split_at_mut(self.border());
        let lead = taps / 2;
        let need = half + taps;
        for (band, src) in [(&mut *low, &from[..half]), (&mut *high, &from[half..])] {
            // band[i] = src[(i - lead) mod half]
            let (mut at, mut i) = ((half * taps - lead) % half, 0);
            while i < need {
                let run = (half - at).min(need - i);
                band[i..i + run].copy_from_slice(&src[at..at + run]);
                (i, at) = (i + run, 0);
            }
        }
        let (low, high) = (&low[..need], &high[..need]);
        let (even, odd) = halves.split_at_mut(half);
        for (phase, out) in [&mut *even, &mut *odd].into_iter().enumerate() {
            let u = phase + taps / 2 - 1;
            let (t0, k) = (u % 2, u / 2 + lead);
            let of = |i: usize| {
                let (s, t) = (i / 2, t0 + i / 2 * 2);
                if i.is_multiple_of(2) {
                    (&low[k - s..], self.bank.low[t])
                } else {
                    (&high[k - s..], self.bank.high[t])
                }
            };
            mix(taps, of, out);
        }
        zip(to, even, odd);
    }
}

/// `o[k] = sum_i c_i x_i[k]` over `n` pairs `(x_i, c_i) = of(i)`, added in the order of `i` from 0.
fn mix<'a>(n: usize, of: impl Fn(usize) -> (&'a [C32], f32), o: &mut [C32]) {
    match n {
        2 => mix2(std::array::from_fn(&of), o),
        4 => mix4(std::array::from_fn(&of), o),
        8 => mix8(std::array::from_fn(&of), o),
        _ => {
            o.fill(C32::default());
            for (x, c) in (0..n).map(of) {
                (o.iter_mut().zip(x)).for_each(|(o, x)| *o += x * c);
            }
        }
    }
}

#[inline(always)]
fn mixed<const N: usize>(of: [(&[C32], f32); N], o: &mut [C32]) {
    let n = o.len();
    let x: [&[C32]; N] = of.map(|p| &p.0[..n]);
    let c = of.map(|p| p.1);
    for (k, o) in o.iter_mut().enumerate() {
        let (mut re, mut im) = (0f32, 0f32);
        for i in 0..N {
            re += x[i][k].re * c[i];
            im += x[i][k].im * c[i];
        }
        *o = C32::new(re, im);
    }
}

macro_rules! mixes {
    ($($name:ident $n:literal),*) => {$(
        #[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
        fn $name(of: [(&[C32], f32); $n], o: &mut [C32]) {
            mixed(of, o);
        }
    )*};
}
mixes!(mix2 2, mix4 4, mix8 8);

/// The even and the odd samples of `x`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn split(x: &[C32], even: &mut [C32], odd: &mut [C32]) {
    for ((x, e), o) in x.as_chunks::<2>().0.iter().zip(even).zip(odd) {
        (*e, *o) = (x[0], x[1]);
    }
}

/// `o[2 k]` = `even[k]`, `o[2 k + 1]` = `odd[k]`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn zip(o: &mut [C32], even: &[C32], odd: &[C32]) {
    for ((o, e), d) in o.as_chunks_mut::<2>().0.iter_mut().zip(even).zip(odd) {
        *o = [*e, *d];
    }
}
