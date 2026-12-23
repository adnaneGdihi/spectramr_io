//! [`Spectral`] on host slices; `fit_spectral.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::MAX_E;
use super::spectral::{KEEP, Spectral};
use crate::core::error::Result;
use multiversion::multiversion;
use std::f64::consts::TAU;

pub(super) type C = [f64; 2];

pub(super) const NAN: C32 = C32::new(f32::NAN, f32::NAN);
/// `(sqrt(5) - 1) / 2`.
const GOLD: f64 = 0.618_033_988_749_894_9;

#[inline(always)]
pub(super) fn mul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// `conj(a) b`.
#[inline(always)]
pub(super) fn cmul(a: C, b: C) -> C {
    [a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
pub(super) fn add(a: C, b: C) -> C {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
pub(super) fn sub(a: C, b: C) -> C {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline(always)]
pub(super) fn size2(a: C) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

#[inline(always)]
pub(super) fn wide(z: C32) -> C {
    [f64::from(z.re), f64::from(z.im)]
}

/// `x` wrapped into `[-half, half)`.
#[inline(always)]
pub(super) fn wrap(x: f64, half: f64) -> f64 {
    let m = (x + half) % (2.0 * half);
    let m = if m < 0.0 { m + 2.0 * half } else { m };
    m - half
}

/// The table of [`Spectral::table_len`], in its parts.
#[derive(Clone, Copy)]
pub(super) struct Parts<'a> {
    pub(super) t: &'a [f64],
    pub(super) half: f64,
    pub(super) rates: &'a [f64],
    pub(super) rotors: &'a [f64],
    pub(super) bases: &'a [f64],
    pub(super) a: &'a [f64],
}

impl<'a> Parts<'a> {
    pub(super) fn of(job: &Spectral, table: &'a [f64]) -> Self {
        let e = job.e;
        let (t, rest) = table.split_at(e);
        let (half, rest) = rest.split_at(1);
        let (rates, rest) = rest.split_at(job.rates);
        let (rotors, rest) = rest.split_at(2 * e * job.grid);
        let (bases, a) = rest.split_at(2 * e * job.rates * job.k);
        Parts {
            t,
            half: half[0],
            rates,
            rotors,
            bases,
            a,
        }
    }
}

#[inline(always)]
pub(super) fn at(values: &[f64], i: usize) -> C {
    [values[2 * i], values[2 * i + 1]]
}

/// `max_R sum_coils ||Q_R^H (rotor z)||^2` and the arg.
#[inline(always)]
fn profile<F: Fn(usize, usize) -> C>(
    job: &Spectral,
    p: &Parts,
    sample: &F,
    rotor: &[C; MAX_E],
) -> (f64, usize) {
    let e = job.e;
    let (mut best, mut arg) = (-1.0, 0);
    for r in 0..job.rates {
        let mut total = 0.0;
        for c in 0..job.coils {
            for k in 0..job.k {
                let q = &p.bases[2 * e * (r * job.k + k)..][..2 * e];
                let mut d = [0.0; 2];
                for (j, &turn) in rotor.iter().take(e).enumerate() {
                    d = add(d, cmul(at(q, j), mul(turn, sample(j, c))));
                }
                total += size2(d);
            }
        }
        if total > best {
            (best, arg) = (total, r);
        }
    }
    (best, arg)
}

#[inline(always)]
fn rotor_at(job: &Spectral, p: &Parts, f: f64) -> [C; MAX_E] {
    let mut r = [[0.0; 2]; MAX_E];
    for (r, t) in r.iter_mut().zip(p.t).take(job.e) {
        let (sin, cos) = (-TAU * f * t).sin_cos();
        *r = [cos, sin];
    }
    r
}

/// The best `keep` entries `(score, grid index, rate)`, sorted.
struct Best {
    list: [(f64, usize, usize); KEEP],
    len: usize,
    keep: usize,
}

impl Best {
    #[inline(always)]
    fn offer(&mut self, item: (f64, usize, usize)) {
        let mut i = self.len;
        while i > 0 && item.0 > self.list[i - 1].0 {
            i -= 1;
        }
        if i >= self.keep {
            return;
        }
        let end = (self.len + 1).min(self.keep);
        self.list.copy_within(i..end - 1, i + 1);
        self.list[i] = item;
        self.len = end;
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn candidates<F: Fn(usize, usize) -> C>(job: &Spectral, table: &[f64], sample: F, out: &mut [C32]) {
    let p = Parts::of(job, table);
    let keep = job.keep;
    out.fill(NAN);
    out[keep] = C32::default();
    let mut size = 0.0;
    for c in 0..job.coils {
        for j in 0..job.e {
            size += size2(sample(j, c));
        }
    }
    if size.is_nan() || size <= 0.0 {
        return;
    }
    let mut best = Best {
        list: [(0.0, 0, 0); KEEP],
        len: 0,
        keep,
    };
    // A maximum of the periodic profile needs its two neighbours: three values are carried.
    let (mut first, mut second) = ((0.0, 0), (0.0, 0));
    let (mut before, mut here) = ((0.0, 0), (0.0, 0));
    let mut top = (-1.0, 0, 0);
    for g in 0..job.grid {
        let mut rotor = [[0.0; 2]; MAX_E];
        let row = &p.rotors[2 * job.e * g..][..2 * job.e];
        for (j, r) in rotor.iter_mut().take(job.e).enumerate() {
            *r = at(row, j);
        }
        let next = profile(job, &p, &sample, &rotor);
        if next.0 > top.0 {
            top = (next.0, g, next.1);
        }
        match g {
            0 => first = next,
            1 => second = next,
            _ => {}
        }
        if g >= 2 && here.0 > before.0 && here.0 >= next.0 {
            best.offer((here.0, g - 1, here.1));
        }
        (before, here) = (here, next);
    }
    let last = job.grid - 1;
    if here.0 > before.0 && here.0 >= first.0 {
        best.offer((here.0, last, here.1));
    }
    if first.0 > here.0 && first.0 >= second.0 {
        best.offer((first.0, 0, first.1));
    }
    if best.len == 0 {
        best.offer(top);
    }
    let step = 2.0 * p.half / job.grid as f64;
    for (m, &(_, g, rate)) in best.list.iter().take(best.len).enumerate() {
        let mut f = -p.half + step * g as f64;
        if job.refine > 0 {
            let score = |f: f64| profile(job, &p, &sample, &rotor_at(job, &p, f)).0;
            let (mut lo, mut hi) = (f - step, f + step);
            let (mut a, mut b) = (hi - GOLD * (hi - lo), lo + GOLD * (hi - lo));
            let (mut fa, mut fb) = (score(a), score(b));
            for _ in 0..job.refine {
                if fa > fb {
                    (hi, b, fb) = (b, a, fa);
                    a = hi - GOLD * (hi - lo);
                    fa = score(a);
                } else {
                    (lo, a, fa) = (a, b, fb);
                    b = lo + GOLD * (hi - lo);
                    fb = score(b);
                }
            }
            f = wrap(0.5 * (lo + hi), p.half);
        }
        out[m] = C32::new(f as f32, 0.0);
        out[keep + 1 + m] = C32::new(rate as f32, 0.0);
    }
    out[keep] = C32::new(1.0, 0.0);
}

pub fn search(
    s: &CpuSpace,
    job: &Spectral,
    table: &[f64],
    y: &[C32],
    out: &mut [C32],
) -> Result<()> {
    let n = s.per_item(y.len())?;
    let (frames, hw) = (job.e * job.coils, job.h_w());
    same("series", n, frames * hw)?;
    same("table", table.len(), job.table_len())?;
    s.pixels((job.planes(), hw), out, frames * job.grid, |item, px, v| {
        let data = &y[item * n..][..n];
        let sample = |j: usize, c: usize| wide(data[(j * job.coils + c) * hw + px]);
        candidates(job, table, sample, v);
    })
}

pub fn pick(s: &CpuSpace, job: &Spectral, cands: &[C32], out: &mut [C32]) -> Result<()> {
    let hw = job.h_w();
    same("candidates", s.per_item(cands.len())?, job.planes() * hw)?;
    s.pixels((2, hw), out, 1, |item, px, v| {
        let c = &cands[item * job.planes() * hw..][..job.planes() * hw];
        (v[0], v[1]) = (c[px], c[(job.keep + 1) * hw + px]);
    })
}

/// The median of the first `n` of `v`, which it sorts.
#[inline(always)]
fn median(v: &mut [f64; 8], n: usize) -> f64 {
    v[..n].sort_unstable_by(f64::total_cmp);
    0.5 * (v[(n - 1) / 2] + v[n / 2])
}

pub fn smooth(
    s: &CpuSpace,
    job: &Spectral,
    table: &[f64],
    (cands, cur): (&[C32], &[C32]),
    next: &mut [C32],
) -> Result<()> {
    let (h, w, hw, keep) = (job.h, job.w, job.h_w(), job.keep);
    same("candidates", s.per_item(cands.len())?, job.planes() * hw)?;
    same("current", s.per_item(cur.len())?, 2 * hw)?;
    let half = table[job.e];
    s.pixels((2, hw), next, 9 * keep, |item, px, v| {
        let c = &cands[item * job.planes() * hw..][..job.planes() * hw];
        let now = &cur[item * 2 * hw..][..2 * hw];
        let own = f64::from(now[px].re);
        (v[0], v[1]) = (now[px], now[hw + px]);
        if own.is_nan() {
            return;
        }
        let (y, x) = (px / w, px % w);
        let (mut around, mut n) = ([0.0; 8], 0);
        for i in y.saturating_sub(1)..(y + 2).min(h) {
            for j in x.saturating_sub(1)..(x + 2).min(w) {
                let other = f64::from(now[i * w + j].re);
                if (i, j) != (y, x) && !other.is_nan() {
                    around[n] = wrap(other - own, half);
                    n += 1;
                }
            }
        }
        if n == 0 {
            return;
        }
        let target = own + median(&mut around, n);
        let mut best = f64::INFINITY;
        for m in 0..keep {
            let f = c[m * hw + px];
            let far = wrap(f64::from(f.re) - target, half).abs();
            if far < best {
                best = far;
                (v[0], v[1]) = (f, c[(keep + 1 + m) * hw + px]);
            }
        }
    })
}
