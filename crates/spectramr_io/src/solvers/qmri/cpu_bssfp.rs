//! [`Cycles`] on host slices; `bssfp.cu` holds the same arithmetic.

use super::bssfp::{Cycles, MAX_CYCLES, Solver};
use super::{bssfp_oracle, bssfp_planet};
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;
use std::f64::consts::{PI, TAU};

/// The samples of one voxel.
pub(super) struct Samples<'a> {
    pub re: &'a [f64],
    pub im: &'a [f64],
    pub cos: &'a [f64],
    pub sin: &'a [f64],
    /// Of the 2 x 2 normal matrix of `cos, sin`.
    pub inverse: &'a [f64],
    /// The cosine and sine of the first increment, which `cos, sin` are counted from.
    pub start: [f64; 2],
}

/// `a`, `b` and the cosine and sine of `2 pi f TR` less the first increment.
pub(super) type Found = (f64, f64, [f64; 2]);

/// The model `m_n` over its amplitude, and its derivatives after `a, b` and the phase.
#[inline(always)]
fn model((a, b, turn): Found, cos: f64, sin: f64) -> [[f64; 2]; 4] {
    // e^{-i y} = u - i v.
    let u = turn[0] * cos + turn[1] * sin;
    let v = turn[1] * cos - turn[0] * sin;
    let d = 1.0 / (1.0 - b * u);
    let m = [(1.0 - a * u) * d, a * v * d];
    let (by_b, by_turn) = (u * d, b * v * d);
    [
        m,
        [-u * d, v * d],
        [m[0] * by_b, m[1] * by_b],
        [a * v * d - m[0] * by_turn, a * u * d - m[1] * by_turn],
    ]
}

/// The squared relative standard deviations of T1 and T2 over the noise variance and `|c|^2`,
/// from the Fisher information with the complex amplitude projected out.
#[inline(always)]
fn spreads(found: Found, s: &Samples, e1: f64, c: f64) -> [f64; 2] {
    let (a, b, _) = found;
    // Sums of <m, d_j> and Re <d_j, d_k>, m = d_0.
    let (mut cross, mut own) = ([[0.0f64; 2]; 4], [[0.0f64; 4]; 4]);
    for (&cos, &sin) in s.cos.iter().zip(s.sin) {
        let d = model(found, cos, sin);
        for j in 0..4 {
            cross[j][0] += d[0][0] * d[j][0] + d[0][1] * d[j][1];
            cross[j][1] += d[0][0] * d[j][1] - d[0][1] * d[j][0];
            for k in j..4 {
                own[j][k] += d[j][0] * d[k][0] + d[j][1] * d[k][1];
            }
        }
    }
    let fisher = |j: usize, k: usize| {
        own[j][k] - (cross[j][0] * cross[k][0] + cross[j][1] * cross[k][1]) / own[0][0]
    };
    // The phase eliminated, then a 2 x 2 inverse.
    let turn = fisher(3, 3);
    let aa = fisher(1, 1) - fisher(1, 3) * fisher(1, 3) / turn;
    let ab = fisher(1, 2) - fisher(1, 3) * fisher(2, 3) / turn;
    let bb = fisher(2, 2) - fisher(2, 3) * fisher(2, 3) / turn;
    let det = aa * bb - ab * ab;
    let lower = a * (1.0 + c) - b * (c + a * a);
    let by_a = ((1.0 + c) - 2.0 * a * b * c - e1 * ((1.0 + c) - 2.0 * a * b)) / lower;
    let by_b = (e1 * (c + a * a) - (1.0 + a * a * c)) / lower;
    let t1 = 1.0 / (e1 * e1.ln());
    let t2 = 1.0 / (a * a.ln());
    [
        t1 * t1 * (by_a * by_a * bb - 2.0 * by_a * by_b * ab + by_b * by_b * aa) / det,
        t2 * t2 * bb / det,
    ]
}

/// The planes of [`Cycles::PLANES`] of one voxel.
#[inline(always)]
fn report(job: &Cycles, s: &Samples, found: Found, b1: f64, out: &mut [C32]) {
    let n = s.re.len() as f64;
    let (a, b, turn) = found;
    let angle = job.angle * b1;
    let (sin, c) = angle.sin_cos();
    let (mut mm, mut re, mut im, mut power, mut mean) = (0.0, 0.0, 0.0, 0.0, [0.0; 2]);
    for k in 0..s.re.len() {
        let m = model(found, s.cos[k], s.sin[k])[0];
        let (x, y) = (s.re[k], s.im[k]);
        mm += m[0] * m[0] + m[1] * m[1];
        re += m[0] * x + m[1] * y;
        im += m[0] * y - m[1] * x;
        power += x * x + y * y;
        mean = [mean[0] + x, mean[1] + y];
    }
    let change = power - (mean[0] * mean[0] + mean[1] * mean[1]) / n;
    let fitted = (re * re + im * im) / mm;
    let size = fitted / mm;
    let left = (power - fitted).max(0.0);
    let e1 = (a * (1.0 + c) - b * (1.0 + a * a * c)) / (a * (1.0 + c) - b * (c + a * a));
    let (t1, t2) = (-job.tr / e1.ln(), -job.tr / a.ln());
    let d = 1.0 - e1 * c - a * a * (e1 - c);
    let m0 = size.sqrt() * d / ((1.0 - e1) * sin) * (job.te / t2).exp();
    let [v1, v2] = spreads(found, s, e1, c).map(|v| v * job.variance / size);
    // A NaN fails every test.
    let ok = power > job.power_min
        && change > job.change_min
        && b1 > 0.0
        && angle < PI
        && a > 0.0
        && a < 1.0
        && b > 0.0
        && b < 1.0
        && e1 > 0.0
        && e1 < 1.0
        && t1 >= job.t1[0]
        && t1 <= job.t1[1]
        && t2 >= job.t2[0]
        && t2 <= job.t2[1]
        && t2 <= 2.0 * t1
        && left <= job.limit * power + job.power_min
        && v1 >= 0.0
        && v1 <= job.spread
        && v2 >= 0.0
        && v2 <= job.spread;
    // 2 pi f TR, the first increment added back.
    let cos = turn[0] * s.start[0] - turn[1] * s.start[1];
    let phase = (turn[0] * s.start[1] + turn[1] * s.start[0]).atan2(cos);
    let value = |x: f64| C32::new(if ok { x as f32 } else { f32::NAN }, 0.0);
    out[0] = value(t1);
    out[1] = value(t2);
    out[2] = value(m0);
    out[3] = value(phase * 1e3 / (TAU * job.tr));
    out[4] = value(t1 * v1.sqrt());
    out[5] = value(t2 * v2.sqrt());
    out[6] = value(left.sqrt());
    out[7] = C32::new(f32::from(u8::from(ok)), 0.0);
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel(job: &Cycles, s: &Samples, b1: f64, out: &mut [C32]) {
    let found = match job.solver {
        Solver::Ellipse => bssfp_planet::find(s),
        Solver::Modes => bssfp_oracle::find(s),
    };
    report(job, s, found, b1, out);
}

pub fn run(
    s: &CpuSpace,
    job: &Cycles,
    table: &[f64],
    b1: Option<&[f32]>,
    y: &[C32],
    planes: &mut [C32],
) -> Result<()> {
    let (hw, n) = (job.h_w, job.n);
    same("series", s.per_item(y.len())?, n * hw)?;
    same("table", table.len(), Cycles::table(n))?;
    same("images", n.max(MAX_CYCLES), MAX_CYCLES)?;
    s.pixels((Cycles::PLANES, hw), planes, 64 * n, |item, v, out| {
        let (mut re, mut im) = ([0.0; MAX_CYCLES], [0.0; MAX_CYCLES]);
        let series = y[item * n * hw..][..n * hw].iter().skip(v).step_by(hw);
        for ((re, im), z) in re.iter_mut().zip(&mut im).zip(series) {
            (*re, *im) = (f64::from(z.re), f64::from(z.im));
        }
        let samples = Samples {
            re: &re[..n],
            im: &im[..n],
            cos: &table[..n],
            sin: &table[n..2 * n],
            inverse: &table[2 * n..2 * n + 3],
            start: [table[2 * n + 3], table[2 * n + 4]],
        };
        let b1 = b1.map_or(1.0, |b| f64::from(b[(item * hw + v) % b.len()]));
        voxel(job, &samples, b1, out);
    })
}
