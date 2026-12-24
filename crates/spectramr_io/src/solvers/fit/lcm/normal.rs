//! The normal equations of an [`Lcm`] over the rows of `model`.

use super::Lcm;
use super::model::Split;
use super::table::penalty;
use multiversion::multiversion;
use num_complex::Complex64 as C64;
use std::f64::consts::{PI, TAU};

const LANES: usize = 8;

/// `sum f(row)` of `M` values in eight partial sums.
#[inline(always)]
pub(super) fn sums<const M: usize>(n: usize, f: impl Fn(usize) -> [f64; M]) -> [f64; M] {
    let mut acc = [[0.0; M]; LANES];
    let whole = n / LANES * LANES;
    for at in (0..whole).step_by(LANES) {
        for (l, acc) in acc.iter_mut().enumerate() {
            let v = f(at + l);
            (0..M).for_each(|m| acc[m] += v[m]);
        }
    }
    let mut out = [0.0; M];
    for lane in &acc {
        (0..M).for_each(|m| out[m] += lane[m]);
    }
    for r in whole..n {
        let v = f(r);
        (0..M).for_each(|m| out[m] += v[m]);
    }
    out
}

/// The normal matrix `(q, q)`, lower part, and the half gradient of `|r|^2` at the last point.
#[derive(Clone)]
pub(super) struct Normal {
    pub(super) a: Vec<f64>,
    pub(super) g: Vec<f64>,
    /// `|r|^2`.
    pub(super) rr: f64,
}

impl Normal {
    pub(super) fn new(q: usize) -> Self {
        Normal {
            a: vec![0.0; q * q],
            g: vec![0.0; q],
            rr: 0.0,
        }
    }

    #[inline(always)]
    pub(super) fn put(&mut self, i: usize, j: usize, v: f64) {
        self.a[i.max(j) * self.g.len() + i.min(j)] = v;
    }
}

/// `sum_r v[r] d[r]`, `v` interleaved.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn project(v: &[f64], d: &Split) -> C64 {
    let v = v.as_chunks::<2>().0;
    let (re, im) = (&d.re[..v.len()], &d.im[..v.len()]);
    let [a, b] = sums(v.len(), |i| {
        let [x, y] = v[i];
        [x * re[i] - y * im[i], x * im[i] + y * re[i]]
    });
    C64::new(a, b)
}

/// The time-domain normal equations: every entry is a part of `sum t^p conj(u_a) u_b`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn time_normal(
    k: usize,
    x: &[f64],
    (u, z, t): (&Split, &Split, &[f64]),
    res: &mut Split,
    out: &mut Normal,
) {
    let r = t.len();
    let part = |m: usize| (&u.re[m * r..][..r], &u.im[m * r..][..r]);
    let (zr, zi) = (&z.re[..r], &z.im[..r]);
    let (er, ei) = (&mut res.re[..r], &mut res.im[..r]);
    (0..r).for_each(|i| (er[i], ei[i]) = (-zr[i], -zi[i]));
    for (m, a) in x[..k].iter().enumerate() {
        let (ur, ui) = part(m);
        (0..r).for_each(|i| {
            er[i] += a * ur[i];
            ei[i] += a * ui[i];
        });
    }
    let phase = 3 * k;
    for (a, xa) in x[..k].iter().enumerate() {
        let (ar, ai) = part(a);
        let (pa, wa) = (TAU * xa, PI * xa);
        for (b, xb) in x[..=a].iter().enumerate() {
            let (br, bi) = part(b);
            let [s0, s1r, s1i, s2r, s2i] = sums(r, |i| {
                let (re, im) = (ar[i] * br[i] + ai[i] * bi[i], ar[i] * bi[i] - ai[i] * br[i]);
                let (tr, ti) = (t[i] * re, t[i] * im);
                [re, tr, ti, t[i] * tr, t[i] * ti]
            });
            let (pb, wb) = (TAU * xb, PI * xb);
            out.put(a, b, s0);
            out.put(k + b, a, -pb * s1i);
            out.put(2 * k + b, a, -wb * s1r);
            out.put(k + a, b, pa * s1i);
            out.put(2 * k + a, b, -wa * s1r);
            out.put(k + a, k + b, pa * pb * s2r);
            out.put(2 * k + a, 2 * k + b, wa * wb * s2r);
            out.put(2 * k + b, k + a, -pa * wb * s2i);
            out.put(2 * k + a, k + b, wa * pb * s2i);
        }
        // Against i times the model, the column of the phase (the data's would count the noise as
        // information), and the residual.
        let [z0, z1r, z1i, g0, g1r, g1i] = sums(r, |i| {
            let (mr, mi) = (zr[i] + er[i], zi[i] + ei[i]);
            let (re, im) = (ar[i] * mr + ai[i] * mi, ar[i] * mi - ai[i] * mr);
            let (gr, gi) = (ar[i] * er[i] + ai[i] * ei[i], ar[i] * ei[i] - ai[i] * er[i]);
            [im, t[i] * re, t[i] * im, gr, t[i] * gr, t[i] * gi]
        });
        out.put(phase, a, -z0);
        out.put(phase, k + a, pa * z1r);
        out.put(phase, 2 * k + a, wa * z1i);
        out.g[a] = g0;
        out.g[k + a] = pa * g1i;
        out.g[2 * k + a] = -wa * g1r;
    }
    let [zz, zg, rr] = sums(r, |i| {
        let (mr, mi) = (zr[i] + er[i], zi[i] + ei[i]);
        [
            mr * mr + mi * mi,
            zr[i] * ei[i] - zi[i] * er[i],
            er[i] * er[i] + ei[i] * ei[i],
        ]
    });
    out.put(phase, phase, zz);
    out.g[phase] = zg;
    out.g[phase + 1] = 0.0;
    out.rr = rr;
}

/// The normal equations of the real part in the window. The columns take the place of the signals:
/// `Re u`, `-2 pi a Im tu`, `-pi a Re tu`, `-Im z`, `-p Im z` and the splines.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(super) fn window_normal(
    k: usize,
    x: &[f64],
    (u, tu, z, p, splines): (&Split, &Split, &Split, &[f64], &[f64]),
    res: &mut Split,
    out: &mut Normal,
) {
    let (r, first) = (p.len(), 3 * k + 2);
    let splines = splines.as_chunks::<5>().0;
    let e = &mut res.re[..r];
    (0..r).for_each(|i| e[i] = -z.re[i]);
    for (m, a) in x[..k].iter().enumerate() {
        let ur = &u.re[m * r..][..r];
        (0..r).for_each(|i| e[i] += a * ur[i]);
    }
    for (e, s) in e.iter_mut().zip(splines) {
        let beta = &x[first + s[0] as usize..][..4];
        *e += beta[0] * s[1] + beta[1] * s[2] + beta[2] * s[3] + beta[3] * s[4];
    }
    let e = &res.re[..r];
    let slope: Vec<f64> = z.im.iter().zip(p).map(|(z, p)| z * p).collect();
    let column = |j: usize| -> (&[f64], f64) {
        let m = j % k;
        match j {
            _ if j < k => (&u.re[m * r..][..r], 1.0),
            _ if j < 2 * k => (&tu.im[m * r..][..r], -TAU * x[m]),
            _ if j < 3 * k => (&tu.re[m * r..][..r], -PI * x[m]),
            _ if j == 3 * k => (&z.im[..r], -1.0),
            _ => (&slope[..r], -1.0),
        }
    };
    for j in 0..first {
        let (c, f) = column(j);
        out.g[j] = f * sums(r, |i| [c[i] * e[i]])[0];
        for l in 0..=j {
            let (d, h) = column(l);
            out.put(j, l, f * h * sums(r, |i| [c[i] * d[i]])[0]);
        }
        for (s, c) in splines.iter().zip(c) {
            let row = first + s[0] as usize;
            for v in 0..4 {
                out.a[(row + v) * out.g.len() + j] += f * c * s[1 + v];
            }
        }
    }
    let q = out.g.len();
    out.g[first..].fill(0.0);
    for (s, e) in splines.iter().zip(e) {
        let row = first + s[0] as usize;
        for v in 0..4 {
            out.g[row + v] += e * s[1 + v];
            for w in 0..=v {
                out.a[(row + v) * q + row + w] += s[1 + v] * s[1 + w];
            }
        }
    }
    out.rr = sums(r, |i| [e[i] * e[i]])[0];
}

/// Adds the penalties, times `noise` for the priors, to `n`; returns the smoothness term and the
/// priors' value.
pub(super) fn penalties(job: &Lcm, x: &[f64], n: &mut Normal) -> [f64; 2] {
    let (k, q) = (job.k, n.g.len());
    let mut smooth = 0.0;
    if let Some(w) = job.window {
        let first = 3 * k + 2;
        let Normal { a, g, .. } = n;
        penalty(w.splines, w.smooth, |i, j, v| {
            let push = v * x[first + j];
            g[first + i] += push;
            smooth += push * x[first + i];
            if j <= i {
                a[(first + i) * q + first + j] += v;
            }
        });
    }
    let noise = (n.rr + smooth) / job.effective();
    let mut prior = 0.0;
    for (group, sd) in [(k, job.sd[0]), (2 * k, job.sd[1])] {
        if sd == 0.0 {
            continue;
        }
        let v = &x[group..][..k];
        let mean = v.iter().sum::<f64>() / k as f64;
        let w = 1.0 / (sd * sd);
        for i in 0..k {
            prior += w * (v[i] - mean) * (v[i] - mean);
            n.g[group + i] += noise * w * (v[i] - mean);
            for j in 0..=i {
                let own = if i == j { 1.0 } else { 0.0 };
                n.a[(group + i) * q + group + j] += noise * w * (own - 1.0 / k as f64);
            }
        }
    }
    if job.sd[2] > 0.0 {
        let (at, w) = (3 * k + 1, 1.0 / (job.sd[2] * job.sd[2]));
        prior += w * x[at] * x[at];
        n.g[at] += noise * w * x[at];
        n.a[at * q + at] += noise * w;
    }
    [smooth, prior]
}
