//! The sums over the samples that [`super::cpu_amares`] takes: `J^T J` in `O(log N)` per pair of
//! lines, and one pass over the samples for the residual and `J^T r`.

use super::jobs::MAX_LINES;
use num_complex::Complex64 as C64;
use std::f64::consts::{PI, TAU};

/// `amp e^{i phase} e^{(-pi width + 2 pi i f) t}`.
#[derive(Clone, Copy, Default)]
pub(super) struct Wave {
    pub amp: f64,
    pub f: f64,
    pub width: f64,
    pub phase: f64,
}

impl Wave {
    /// The wave of amplitude one at time `t`.
    #[inline(always)]
    fn at(&self, t: f64) -> C64 {
        C64::from_polar((-PI * self.width * t).exp(), TAU * self.f * t + self.phase)
    }

    /// The factor from one sample to the next.
    #[inline(always)]
    fn step(&self, dt: f64) -> C64 {
        C64::from_polar((-PI * self.width * dt).exp(), TAU * self.f * dt)
    }
}

/// `sum_{n < len} n^k z^n` for `k = 0, 1, 2` by binary doubling. Every step adds sums of the
/// same kind, so nothing cancels near `z = 1`, as the closed forms do.
#[inline(always)]
fn power_sums(z: C64, len: usize) -> [C64; 3] {
    let (mut s, mut zm, mut m) = ([C64::ZERO; 3], C64::ONE, 0.0f64);
    for bit in (0..usize::BITS - len.leading_zeros()).rev() {
        s = [
            s[0] + zm * s[0],
            s[1] + zm * (s[1] + s[0] * m),
            s[2] + zm * (s[2] + s[1] * (2.0 * m) + s[0] * (m * m)),
        ];
        (zm, m) = (zm * zm, 2.0 * m);
        if len >> bit & 1 == 1 {
            s = [s[0] + zm, s[1] + zm * m, s[2] + zm * (m * m)];
            (zm, m) = (zm * z, m + 1.0);
        }
    }
    s
}

/// `sum_{n < len} (t0 + dt n)^k z^n`; for `t0 >= 0` again a sum of terms of one sign.
#[inline(always)]
fn time_sums(z: C64, len: usize, t0: f64, dt: f64) -> [C64; 3] {
    let [a, b, c] = power_sums(z, len);
    [
        a,
        a * t0 + b * dt,
        a * (t0 * t0) + b * (2.0 * t0 * dt) + c * (dt * dt),
    ]
}

/// Column `i` of line `a` is `beta t^p` times the wave of amplitude one. For every pair of
/// columns of the lines `b <= a`, `add((a, i), (b, j), sum_n Re(conj(J_ai) J_bj))`.
#[inline(always)]
pub(super) fn gram<const M: usize>(
    waves: &[Wave],
    columns: &[[(C64, usize); M]; MAX_LINES],
    (len, t0, dt): (usize, f64, f64),
    mut add: impl FnMut((usize, usize), (usize, usize), f64),
) {
    let (mut first, mut step) = ([C64::ZERO; MAX_LINES], [C64::ZERO; MAX_LINES]);
    for (r, w) in waves.iter().enumerate() {
        (first[r], step[r]) = (w.at(t0), w.step(dt));
    }
    for a in 0..waves.len() {
        for b in 0..=a {
            let w = first[a].conj() * first[b];
            let sums = time_sums(step[a].conj() * step[b], len, t0, dt).map(|s| w * s);
            for (i, &(left, p)) in columns[a].iter().enumerate() {
                for (j, &(right, o)) in columns[b].iter().enumerate() {
                    add((a, i), (b, j), (left.conj() * right * sums[p + o]).re);
                }
            }
        }
    }
}

/// Samples between restarts of the recurrence of a line.
const BLOCK: usize = 32;
/// Partial sums of a reduction, so that it vectorises.
const LANES: usize = 8;

/// With `res = sum waves - z`: `||res||^2`, and in `out[r][k]` the sum `sum_n t^k conj(u_r) res`
/// for the wave `u_r` of amplitude one. A line is a geometric series in the sample: one `exp` and
/// `sincos` per block, then one complex product per sample.
#[inline(always)]
pub(super) fn project(
    waves: &[Wave],
    (z, t0, dt): (&[f64], f64, f64),
    out: &mut [[C64; 2]; MAX_LINES],
) -> f64 {
    *out = [[C64::ZERO; 2]; MAX_LINES];
    let mut step = [C64::ZERO; MAX_LINES];
    for (step, w) in step.iter_mut().zip(waves) {
        *step = w.step(dt);
    }
    let mut rr = [0.0; LANES];
    for (block, z) in z.chunks(2 * BLOCK).enumerate() {
        let n = z.len() / 2;
        let times: [f64; BLOCK] = std::array::from_fn(|i| t0 + dt * (block * BLOCK + i) as f64);
        // Rows past `n` stay 0.
        let (mut re, mut im) = ([0.0; BLOCK], [0.0; BLOCK]);
        for (i, zn) in z.as_chunks::<2>().0.iter().enumerate() {
            (re[i], im[i]) = (-zn[0], -zn[1]);
        }
        let mut u = [([0.0; BLOCK], [0.0; BLOCK]); MAX_LINES];
        for ((w, &s), (ur, ui)) in waves.iter().zip(&step).zip(&mut u) {
            let mut v = w.at(times[0]);
            for i in 0..n {
                (ur[i], ui[i]) = (v.re, v.im);
                v *= s;
            }
            for i in 0..BLOCK {
                re[i] += w.amp * ur[i];
                im[i] += w.amp * ui[i];
            }
        }
        for i in 0..BLOCK {
            rr[i % LANES] += re[i] * re[i] + im[i] * im[i];
        }
        for ((ur, ui), out) in u.iter().zip(out.iter_mut()).take(waves.len()) {
            let mut sum = [[0.0; LANES]; 4];
            for i in 0..BLOCK {
                let (er, ei) = (ur[i] * re[i] + ui[i] * im[i], ur[i] * im[i] - ui[i] * re[i]);
                let l = i % LANES;
                sum[0][l] += er;
                sum[1][l] += ei;
                sum[2][l] += times[i] * er;
                sum[3][l] += times[i] * ei;
            }
            let [a, b, c, d] = sum.map(|s| s.iter().sum::<f64>());
            out[0] += C64::new(a, b);
            out[1] += C64::new(c, d);
        }
    }
    rr.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The doubling against the direct sums: undamped, damped, near `z = 1`, and `t0 > 0`.
    #[test]
    fn time_sums_are_the_direct_sums() {
        let dt = 5e-4;
        let steps = [
            C64::ONE,
            C64::from_polar(1.0, 1e-9),
            C64::from_polar(1.0, 2.5),
            C64::from_polar(0.999_999_9, -1e-7),
            C64::from_polar(0.97, 0.4),
            C64::new(0.5, 0.0),
        ];
        for z in steps {
            for len in [1, 2, 3, 31, 512, 4095, 4096] {
                for t0 in [0.0, 9.0 * dt] {
                    let got = time_sums(z, len, t0, dt);
                    for (k, got) in got.iter().enumerate() {
                        let terms = (0..len).map(|n| {
                            let t = t0 + dt * n as f64;
                            C64::from_polar(z.norm().powi(n as i32), z.arg() * n as f64)
                                * t.powi(k as i32)
                        });
                        let (want, size) =
                            terms.fold((C64::ZERO, 0.0), |(s, m), v| (s + v, m + v.norm()));
                        assert!(
                            (got - want).norm() <= 1e-11 * size,
                            "z {z}, len {len}, t0 {t0}, k {k}: {got} against {want}"
                        );
                    }
                }
            }
        }
    }

    /// `gram` and `project` against the Jacobian summed sample by sample, with two nearly equal
    /// lines and an undamped one.
    #[test]
    fn gram_and_projection_are_the_direct_sums() {
        let wave = |amp, f, width, phase| Wave {
            amp,
            f,
            width,
            phase,
        };
        let waves = [
            wave(3.0, 40.0, 8.0, 0.3),
            wave(-2.0, 40.001, 8.0, -1.0),
            wave(1.0, -90.0, 0.0, 2.0),
        ];
        let (dt, t0, len) = (5e-4, 3.0 * 5e-4, 101);
        let z: Vec<f64> = (0..2 * len).map(|i| (i as f64 * 0.37).sin()).collect();
        let columns = [[(C64::ONE, 0), (C64::new(0.0, 7.0), 1)]; MAX_LINES];
        let column = |a: usize, i: usize, n: usize| {
            let t = t0 + dt * n as f64;
            columns[a][i].0 * waves[a].at(t) * t.powi(columns[a][i].1 as i32)
        };
        gram(&waves, &columns, (len, t0, dt), |(a, i), (b, j), got| {
            let want: f64 = (0..len)
                .map(|n| (column(a, i, n).conj() * column(b, j, n)).re)
                .sum();
            let size = |a, i| {
                (0..len)
                    .map(|n| column(a, i, n).norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            };
            assert!(
                (got - want).abs() <= 1e-11 * size(a, i) * size(b, j),
                "{a}{i} {b}{j}"
            );
        });
        let mut got = [[C64::ZERO; 2]; MAX_LINES];
        let rr = project(&waves, (&z, t0, dt), &mut got);
        let res: Vec<C64> = (0..len)
            .map(|n| {
                let t = t0 + dt * n as f64;
                waves.iter().map(|w| w.at(t) * w.amp).sum::<C64>()
                    - C64::new(z[2 * n], z[2 * n + 1])
            })
            .collect();
        let want: f64 = res.iter().map(C64::norm_sqr).sum();
        assert!((rr - want).abs() <= 1e-11 * want);
        for (r, w) in waves.iter().enumerate() {
            for (k, got) in got[r].iter().enumerate() {
                let want: C64 = (0..len)
                    .map(|n| {
                        let t = t0 + dt * n as f64;
                        w.at(t).conj() * res[n] * t.powi(k as i32)
                    })
                    .sum();
                assert!(
                    (got - want).norm() <= 1e-9 * (1.0 + want.norm()),
                    "line {r}, k {k}"
                );
            }
        }
    }
}
