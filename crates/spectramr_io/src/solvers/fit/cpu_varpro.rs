//! [`Varpro`] on host slices; `fit.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::{MAX_E, Varpro, VarproRule};
use crate::core::error::Result;
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);
/// `(sqrt(5) - 1) / 2`.
const GOLD: f64 = 0.618_033_988_749_894_9;

/// Grid points searched together.
const LANES: usize = 8;

/// The unit bases `(G, E)` as `(G / LANES, E)` rows of lanes, the last block filled with zeros.
fn by_lanes(bases: &[f64], e: usize) -> Vec<[f64; LANES]> {
    let mut out = Vec::with_capacity(bases.len().div_ceil(LANES) + e);
    for block in bases.chunks(LANES * e) {
        for k in 0..e {
            let mut row = [0.0; LANES];
            for (l, q) in block.chunks_exact(e).enumerate() {
                row[l] = q[k];
            }
            out.push(row);
        }
    }
    out
}

/// The series of one voxel in the order of `t`, and the decays of a time constant.
struct Voxel<'a> {
    t: &'a [f64],
    z: [[f64; 2]; MAX_E],
    job: &'a Varpro,
}

impl Voxel<'_> {
    /// `|<q, s z>|^2` for the unit basis `q`, `s` flipping the first `flip` points.
    #[inline(always)]
    fn score(&self, q: &[f64], flip: usize) -> f64 {
        let mut d = [0.0; 2];
        for (k, q) in q.iter().enumerate() {
            let s = if k < flip { -q } else { *q };
            d[0] += s * self.z[k][0];
            d[1] += s * self.z[k][1];
        }
        d[0] * d[0] + d[1] * d[1]
    }

    /// The basis of `T`, its mean taken out when the model has a constant; returns `(mean, ||q||^2)`.
    #[inline(always)]
    fn decays(&self, time: f64, q: &mut [f64]) -> (f64, f64) {
        let mut mean = 0.0;
        let basis = self.job.basis(time);
        for (q, t) in q.iter_mut().zip(self.t) {
            *q = basis(*t);
            mean += *q;
        }
        mean = if self.job.constant {
            mean / self.t.len() as f64
        } else {
            0.0
        };
        let mut size = 0.0;
        for q in q.iter_mut() {
            *q -= mean;
            size += *q * *q;
        }
        (mean, size)
    }

    #[inline(always)]
    fn at(&self, time: f64, flip: usize) -> f64 {
        let mut q = [0.0; MAX_E];
        let q = &mut q[..self.t.len()];
        let (_, size) = self.decays(time, q);
        if size > 0.0 {
            self.score(q, flip) / size
        } else {
            0.0
        }
    }
}

/// `tables`: `t[E]` sorted, `order[E]`, `grid[G]`, the unit bases `(G, E)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C32>(
    job: &Varpro,
    tables: &[f64],
    lanes: &[[f64; LANES]],
    sample: F,
    out: &mut [C32],
) {
    let e = job.e;
    let (t, rest) = tables.split_at(e);
    let (order, rest) = rest.split_at(e);
    let (grid, bases) = rest.split_at(job.grid);
    out.fill(NAN);
    let valid = out.len() - 1;
    out[valid] = C32::default();
    let mut v = Voxel {
        t,
        z: [[0.0; 2]; MAX_E],
        job,
    };
    let mut size = 0.0;
    for k in 0..e {
        let y = sample(order[k] as usize);
        let (re, im) = (f64::from(y.re), f64::from(y.im));
        v.z[k] = if job.magnitude {
            [re.hypot(im), 0.0]
        } else {
            [re, im]
        };
        size += re * re + im * im;
    }
    if size.is_nan() || size <= 0.0 {
        return;
    }
    // `dc[p]`: what the constant takes with the first `p` points flipped.
    let flips = if job.polarity { e } else { 1 };
    let mut dc = [0.0; MAX_E];
    let mut sum = [0.0; 2];
    for z in &v.z[..e] {
        sum = [sum[0] + z[0], sum[1] + z[1]];
    }
    // The residual of one constant, the model the recovery must beat.
    let flat = size - (sum[0] * sum[0] + sum[1] * sum[1]) / e as f64;
    for (dc, z) in dc.iter_mut().zip(&v.z).take(flips) {
        if job.constant {
            *dc = (sum[0] * sum[0] + sum[1] * sum[1]) / e as f64;
        }
        sum = [sum[0] - 2.0 * z[0], sum[1] - 2.0 * z[1]];
    }
    let (mut best, mut at, mut flip) = (-1.0, 0, 0);
    for (block, q) in lanes.chunks_exact(e).enumerate() {
        let mut d = [[0.0; LANES]; 2];
        for (q, z) in q.iter().zip(&v.z) {
            for l in 0..LANES {
                d[0][l] += q[l] * z[0];
                d[1][l] += q[l] * z[1];
            }
        }
        // Each grid point's best flip, the lowest of equals.
        let (mut most, mut flipped) = ([-1.0; LANES], [0.0; LANES]);
        for p in 0..flips {
            let (z, points) = (v.z[p], p as f64);
            for l in 0..LANES {
                let score = dc[p] + d[0][l] * d[0][l] + d[1][l] * d[1][l];
                let more = score > most[l];
                most[l] = if more { score } else { most[l] };
                flipped[l] = if more { points } else { flipped[l] };
                // Flipping one more point takes twice its term off the product.
                d[0][l] -= 2.0 * q[p][l] * z[0];
                d[1][l] -= 2.0 * q[p][l] * z[1];
            }
        }
        for (l, g) in (block * LANES..job.grid).take(LANES).enumerate() {
            let p = flipped[l] as usize;
            if most[l] > best || (most[l] == best && p < flip) {
                (best, at, flip) = (most[l], g, p);
            }
        }
    }
    // Golden sections around the best grid point, for one polarity.
    let search = |v: &Voxel, flip: usize| {
        let (mut lo, mut hi) = (grid[at.saturating_sub(1)], grid[(at + 1).min(job.grid - 1)]);
        let (mut a, mut b) = (hi - GOLD * (hi - lo), lo + GOLD * (hi - lo));
        let (mut fa, mut fb) = (v.at(a, flip), v.at(b, flip));
        for _ in 0..job.refine {
            if fa > fb {
                (hi, b, fb) = (b, a, fa);
                a = hi - GOLD * (hi - lo);
                fa = v.at(a, flip);
            } else {
                (lo, a, fa) = (a, b, fb);
                b = lo + GOLD * (hi - lo);
                fb = v.at(b, flip);
            }
        }
        // Without refinement the best grid point, not the middle of its neighbours.
        match job.refine {
            0 => (grid[at], at == 0 || at == job.grid - 1),
            _ => (0.5 * (lo + hi), lo == grid[0] || hi == grid[job.grid - 1]),
        }
    };
    let (mut time, mut bound) = search(&v, flip);
    // Near a null two polarities fit alike on the grid: a fixed efficiency refines both
    // neighbours too. Flipping all the points is flipping none, the sign being free.
    if job.recovery[0] > 0.0 && job.polarity {
        let (grid_flip, mut top) = (flip, v.at(time, flip));
        for other in [(grid_flip + e - 1) % e, (grid_flip + 1) % e] {
            let found = search(&v, other);
            let score = v.at(found.0, other);
            if score > top {
                (top, flip, (time, bound)) = (score, other, found);
            }
        }
    }
    let edges = [0, job.grid - 1].map(|g| size - dc[flip] - v.score(&bases[g * e..][..e], flip));
    for z in &mut v.z[..flip] {
        *z = [-z[0], -z[1]];
    }
    let mut q = [0.0; MAX_E];
    let (mean, norm) = v.decays(time, &mut q[..e]);
    if bound || norm <= 0.0 {
        return;
    }
    let (mut amp, mut sum) = ([0.0; 2], [0.0; 2]);
    for (q, z) in q.iter().zip(&v.z).take(e) {
        for c in 0..2 {
            amp[c] += q * z[c];
            sum[c] += z[c];
        }
    }
    let amp = amp.map(|x| x / norm);
    let base = if job.constant {
        [0, 1].map(|c| sum[c] / e as f64 - amp[c] * mean)
    } else {
        [0.0; 2]
    };
    let mut r2 = 0.0;
    for (q, z) in q.iter().zip(&v.z).take(e) {
        for c in 0..2 {
            r2 += (z[c] - base[c] - amp[c] * (q + mean)).powi(2);
        }
    }
    // Better than one constant at level `alpha` (F test, two numerator degrees of freedom: T and
    // the amplitude), and no worse than a bound only by rounding. Precision is not tested.
    let beyond = |other: f64| other - r2 > 1e-12 * size;
    let better = beyond(flat) && (r2 / flat).powf(0.5 * job.dof()) <= job.alpha;
    if !better || !edges.into_iter().all(beyond) {
        return;
    }
    let real = |x: f64| C32::new(x as f32, 0.0);
    let pair = |x: [f64; 2]| C32::new(x[0] as f32, x[1] as f32);
    let residual = real(r2.sqrt());
    match job.rule {
        VarproRule::T1 if job.recovery[0] > 0.0 => {
            // `amp` is M0; a and b of `S = a + b exp(-TI / T1)`.
            let [eff, tr] = job.recovery;
            // Magnitudes carry no phase: the sign is the restored polarity's.
            let amp = match job.magnitude && amp[0] < 0.0 {
                true => amp.map(|x| -x),
                false => amp,
            };
            if amp == [0.0; 2] {
                return;
            }
            let top = 1.0 + (2.0 * eff - 1.0) * (-tr / time).exp();
            let a = amp.map(|x| x * top);
            let b = amp.map(|x| -2.0 * eff * x);
            out[..5].copy_from_slice(&[real(time), pair(a), pair(b), real(eff), residual]);
        }
        VarproRule::T1 => {
            // Re(-b / a), of S = a + b exp(-TI / T1).
            let power = base[0] * base[0] + base[1] * base[1];
            let ratio = -(amp[0] * base[0] + amp[1] * base[1]) / power;
            let t1 = if job.look_locker {
                time * (ratio - 1.0)
            } else {
                time
            };
            if power.is_nan() || power <= 0.0 || t1.is_nan() || t1 <= 0.0 {
                return;
            }
            let out_of = [real(t1), pair(base), pair(amp), real(ratio / 2.0), residual];
            out[..5].copy_from_slice(&out_of);
        }
        VarproRule::R2Star => {
            if amp[0].is_nan() || amp[0] <= 0.0 {
                return;
            }
            let out_of = [
                real(1.0 / time),
                real(time),
                real(amp[0]),
                real(base[0]),
                residual,
            ];
            out[..5].copy_from_slice(&out_of);
        }
    }
    out[valid] = real(1.0);
}

pub fn run(s: &CpuSpace, job: &Varpro, tables: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    same("series", n, job.e * job.h_w)?;
    same("tables", tables.len(), job.table_len())?;
    let lanes = by_lanes(&tables[2 * job.e + job.grid..], job.e);
    let flips = if job.polarity { job.e } else { 1 };
    let work = flips * job.grid * job.e / 4;
    s.pixels((job.planes(), job.h_w), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        voxel(job, tables, &lanes, |k| series[k * job.h_w + px], v);
    })
}
