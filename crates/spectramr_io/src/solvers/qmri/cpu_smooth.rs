//! [`super::Smooth`] on host slices; `backend/cuda/solvers/qmri_smooth.cu` holds the same
//! arithmetic.

use super::smooth::{Echoes, Part};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::solvers::field::held;
use crate::solvers::forest;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;

/// Fixed point of the votes, whose sums do not depend on the order.
const ONE: f64 = 4_294_967_296.0;

/// The rows of [`Echoes::table_len`].
struct Lags<'a> {
    count: usize,
    lags: &'a [f64],
    pairs: &'a [f64],
}

impl<'a> Lags<'a> {
    fn of(job: &Echoes, table: &'a [f64]) -> Self {
        let (lags, pairs) = table[1..].split_at(2 * job.pairs());
        Lags {
            count: table[0] as usize,
            lags,
            pairs,
        }
    }

    /// `w_l` and `w_min^2 / w_l^2`.
    #[inline(always)]
    fn lag(&self, l: usize) -> (f64, f64) {
        (self.lags[2 * l], self.lags[2 * l + 1])
    }
}

/// `f(item, row, out row)` over every row of `out`, `(items, h, w)`.
fn rows(
    s: &CpuSpace,
    (h, w): (usize, usize),
    cost: usize,
    out: &mut [C32],
    f: impl Fn(usize, usize, &mut [C32]) + Sync,
) -> Result<()> {
    same("planes", s.per_item(out.len())?, h * w)?;
    let threads = threads_for(cost * out.len(), s.threads());
    let tasks: Vec<_> = out.chunks_mut(w).enumerate().collect();
    try_for_each_owned(tasks, threads, |(r, row)| {
        f(r / h, r % h, row);
        Ok::<(), Error>(())
    })
}

pub fn lag_sums(
    s: &CpuSpace,
    job: &Echoes,
    table: &[f64],
    (y, unit): (&[C32], &[f64]),
    g: &mut [C32],
    (field, trust): (&mut [C32], &mut [C32]),
) -> Result<()> {
    let (hw, t) = (job.h_w(), Lags::of(job, table));
    same("series", s.per_item(y.len())?, job.e * hw)?;
    same("lags", s.per_item(g.len())?, job.pairs() * hw)?;
    let power = |i: usize, v: usize| {
        let z = (0..job.e).map(|e| y[(i * job.e + e) * hw + v]);
        z.map(|z| f64::from(z.re).powi(2) + f64::from(z.im).powi(2))
            .sum::<f64>()
    };
    let inside = |i: usize, v: usize| {
        let p = power(i, v);
        p > job.power_min && p.is_finite()
    };
    for (out, one) in [(field, C32::new(0.0, 1.0)), (trust, held(1.0))] {
        rows(s, (job.h, job.w), 8 * job.e, out, |i, r, row| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = if inside(i, r * job.w + x) {
                    one
                } else {
                    C32::default()
                };
            }
        })?;
    }
    s.pixels((job.pairs(), hw), g, 8 * job.pairs(), |i, v, out| {
        out.fill(C32::default());
        if !inside(i, v) {
            return;
        }
        let k = if unit[i] > 0.0 { 1.0 / unit[i] } else { 0.0 };
        let mut sums = [[0.0; 2]; Echoes::MAX * (Echoes::MAX - 1) / 2];
        let z = |e: f64| {
            let z = y[(i * job.e + e as usize) * hw + v];
            [f64::from(z.re) * k, f64::from(z.im) * k]
        };
        for p in t.pairs.as_chunks::<5>().0 {
            let (a, b) = (z(p[0]), z(p[1]));
            let c = [a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0]];
            let sum = &mut sums[p[2] as usize];
            sum[0] += c[0] * p[3] - c[1] * p[4];
            sum[1] += c[0] * p[4] + c[1] * p[3];
        }
        for (o, v) in out.iter_mut().zip(&sums) {
            *o = C32::new(v[0] as f32, v[1] as f32);
        }
    })
}

/// A voxel's gain at `f`, less what it pays to lie away from 0.
#[inline(always)]
fn vote(t: &Lags, turns: &[[f64; 2]], pay: f64, g: impl Fn(usize) -> C32) -> i64 {
    let mut sum = 0.0;
    for (l, turn) in turns.iter().enumerate() {
        let (a, b) = (f64::from(g(l).re), f64::from(g(l).im));
        sum += (a * turn[0] - b * turn[1] - pay * (a * a + b * b).sqrt()) * t.lag(l).1;
    }
    (sum * ONE).round_ties_even() as i64
}

pub fn start(
    s: &CpuSpace,
    job: &Echoes,
    table: &[f64],
    grid: &[f64],
    (g, forest): (&[C32], &[C32]),
    field: &mut [C32],
) -> Result<()> {
    let (hw, t) = (job.h_w(), Lags::of(job, table));
    let n = job.pairs() * hw;
    same("fields", s.per_item(field.len())?, hw)?;
    same("lags", s.per_item(g.len())?, n)?;
    same("forest", forest.len(), field.len())?;
    let top = grid.iter().fold(0.0, |m: f64, f| m.max(f.abs()));
    let threads = threads_for(8 * t.count * grid.len() * field.len(), s.threads());
    let tasks: Vec<_> = field.chunks_mut(hw).enumerate().collect();
    try_for_each_owned(tasks, threads, |(i, field)| {
        let (g, forest) = (&g[i * n..][..n], &forest[i * hw..][..hw]);
        let mut best = vec![(i64::MIN, 0.0); hw];
        let mut votes = vec![0i64; hw];
        for &f in grid {
            votes.fill(0);
            let turns: Vec<[f64; 2]> = (0..t.count)
                .map(|l| {
                    let (sin, cos) = (t.lag(l).0 * f).sin_cos();
                    [cos, sin]
                })
                .collect();
            let pay = if top > 0.0 {
                Echoes::TOWARD_ZERO * f.abs() / top
            } else {
                0.0
            };
            for v in (0..hw).filter(|&v| field[v].im != 0.0) {
                votes[forest::of(forest, v).0] += vote(&t, &turns, pay, |l| g[l * hw + v]);
            }
            for (best, &sum) in best.iter_mut().zip(&votes) {
                if sum > best.0 {
                    *best = (sum, f);
                }
            }
        }
        for (v, o) in field.iter_mut().enumerate().filter(|(_, o)| o.im != 0.0) {
            o.re = best[forest::of(forest, v).0].1 as f32;
        }
        Ok::<(), Error>(())
    })
}

/// `f(offset)` summed over the neighbours of pixel `(r, x)`: up, left, right, down.
#[inline(always)]
fn around((h, w): (usize, usize), (r, x): (usize, usize), f: impl Fn(usize) -> f64) -> f64 {
    let v = r * w + x;
    let mut sum = 0.0;
    if r > 0 {
        sum += f(v - w);
    }
    if x > 0 {
        sum += f(v - 1);
    }
    if x + 1 < w {
        sum += f(v + 1);
    }
    if r + 1 < h {
        sum += f(v + w);
    }
    sum
}

pub fn surrogate(
    s: &CpuSpace,
    part: Part,
    job: &Echoes,
    table: &[f64],
    lam: f64,
    (g, field): (&[C32], &[C32]),
    (curve, rhs): (&mut [C32], &mut [C32]),
) -> Result<()> {
    let (hw, plane, t) = (job.h_w(), (job.h, job.w), Lags::of(job, table));
    let n = job.pairs() * hw;
    same("fields", s.per_item(field.len())?, hw)?;
    same("lags", s.per_item(g.len())?, n)?;
    same("curvatures", s.per_item(curve.len())?, hw)?;
    same("right-hand side", rhs.len(), curve.len())?;
    let threads = threads_for(200 * t.count * curve.len(), s.threads());
    let pairs = curve.chunks_mut(job.w).zip(rhs.chunks_mut(job.w));
    let tasks: Vec<_> = pairs.enumerate().collect();
    try_for_each_owned(tasks, threads, |(row, (curve, rhs))| {
        let (i, r) = (row / job.h, row % job.h);
        let (g, field) = (&g[i * n..][..n], &field[i * hw..][..hw]);
        for (x, (curve, rhs)) in curve.iter_mut().zip(rhs).enumerate() {
            let v = r * job.w + x;
            (*curve, *rhs) = (C32::default(), C32::default());
            if field[v].im == 0.0 {
                continue;
            }
            let f = f64::from(field[v].re);
            let (mut bend, mut slope, mut value) = (0.0, 0.0, 0.0);
            for l in 0..t.count {
                let (w, z) = (t.lag(l).0, g[l * hw + v]);
                let (sin, cos) = (w * f).sin_cos();
                let (a, b) = (f64::from(z.re), f64::from(z.im));
                let (re, im) = (a * cos - b * sin, a * sin + b * cos);
                let angle = im.atan2(re);
                bend += if angle.abs() > 1e-8 { im / angle } else { re };
                slope += im / w;
                value += ((a * a + b * b).sqrt() - re) / (w * w);
            }
            let near = |u: usize| f64::from(field[u].im);
            let step = |u: usize| near(u) * (f - f64::from(field[u].re));
            let whole = bend + lam * around(plane, (r, x), near);
            let scale = if whole > 0.0 { 1.0 / whole.sqrt() } else { 0.0 };
            *curve = C32::new(bend as f32, scale as f32);
            rhs.re = match part {
                Part::Step => -scale * (slope + lam * around(plane, (r, x), step)),
                Part::Value => value + 0.25 * lam * around(plane, (r, x), |u| step(u) * step(u)),
            } as f32;
        }
        Ok::<(), Error>(())
    })
}

/// One row of [`curvature`]; `up` and `down` are the rows beside it, empty at the edge.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn curvature_row(lam: f32, curve: [&[C32]; 3], x: [&[C32]; 3], out: &mut [C32]) {
    let w = out.len();
    let (c, z) = (&curve[1][..w], &x[1][..w]);
    for v in 0..w {
        // S x of the voxel, and the number of neighbours by the diagonal.
        out[v] = C32::new(c[v].re * c[v].im * z[v].re, c[v].im * z[v].re);
    }
    for k in [0, 2] {
        if curve[k].is_empty() {
            continue;
        }
        let (d, y) = (&curve[k][..w], &x[k][..w]);
        for v in 0..w {
            let there = if d[v].im > 0.0 { lam } else { 0.0 };
            out[v].re += there * (c[v].im * z[v].re - d[v].im * y[v].re);
        }
    }
    for v in 1..w {
        let there = if c[v].im > 0.0 && c[v - 1].im > 0.0 {
            lam
        } else {
            0.0
        };
        let flow = there * (c[v].im * z[v].re - c[v - 1].im * z[v - 1].re);
        out[v].re += flow;
        out[v - 1].re -= flow;
    }
    for v in 0..w {
        out[v] = C32::new(out[v].re * c[v].im, 0.0);
    }
}

pub fn curvature(
    s: &CpuSpace,
    job: &Echoes,
    lam: f64,
    (curve, x): (&[C32], &[C32]),
    out: &mut [C32],
) -> Result<()> {
    let (hw, w) = (job.h_w(), job.w);
    same("curvatures", curve.len(), out.len())?;
    same("vectors", x.len(), out.len())?;
    rows(s, (job.h, w), 16, out, |i, r, row| {
        let at = i * hw + r * w;
        let up = if r > 0 { at - w..at } else { 0..0 };
        let down = if r + 1 < job.h {
            at + w..at + 2 * w
        } else {
            0..0
        };
        let near = [up, at..at + w, down];
        let c = near.clone().map(|k| &curve[k]);
        let z = near.map(|k| &x[k]);
        curvature_row(lam as f32, c, z, row);
    })
}

pub fn advance(s: &CpuSpace, (curve, x): (&[C32], &[C32]), field: &mut [C32]) -> Result<()> {
    same("curvatures", curve.len(), field.len())?;
    same("steps", x.len(), field.len())?;
    s.each(field, |_, at, chunk| {
        for (k, f) in chunk.iter_mut().enumerate() {
            f.re += curve[at + k].im * x[at + k].re;
        }
    })
}

pub fn guess(s: &CpuSpace, h_w: usize, field: &[C32], start: &mut [C32]) -> Result<()> {
    same("start", start.len(), 2 * field.len())?;
    s.each(start, |i, at, chunk| {
        for (k, o) in chunk.iter_mut().enumerate() {
            let v = at + k - 2 * i * h_w;
            *o = match v < h_w {
                true if field[i * h_w + v].im != 0.0 => C32::new(field[i * h_w + v].re, 0.0),
                true => C32::new(f32::NAN, 0.0),
                false => C32::default(),
            };
        }
    })
}
