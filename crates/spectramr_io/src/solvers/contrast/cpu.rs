//! [`Formula`] on host slices; `contrast.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::{Formula, Ops, Rule};
use crate::core::error::Result;
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);

fn real(v: f64) -> C32 {
    C32::new(v as f32, 0.0)
}

/// `Z` at offset `x` by linear interpolation, NaN outside the measured offsets.
fn at(x: f64, offsets: &[f64], z: impl Fn(usize) -> f64) -> f64 {
    let n = offsets.len();
    if !(x >= offsets[0] && x <= offsets[n - 1]) {
        return f64::NAN;
    }
    let j = offsets.partition_point(|&o| o <= x).clamp(1, n - 1);
    let t = (x - offsets[j - 1]) / (offsets[j] - offsets[j - 1]);
    z(j - 1) * (1.0 - t) + z(j) * t
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize, usize) -> C32>(
    job: &Formula,
    table: &[f64],
    aux: f64,
    sample: F,
    out: &mut [C32],
) {
    let (e, last) = (job.e, out.len() - 1);
    out.fill(NAN);
    out[last] = C32::default();
    let re = |k: usize| f64::from(sample(k, 0).re);
    let size = |k: usize| f64::from(sample(k, 0).re).hypot(f64::from(sample(k, 0).im));
    match job.rule {
        Rule::Ratio => {
            let (a, b) = table.split_at(e);
            let v = |k: usize| if job.magnitude { size(k) } else { re(k) };
            let num: f64 = (0..e).map(|k| a[k] * v(k)).sum();
            let den: f64 = match job.per_voxel {
                true => aux,
                false => (0..e).map(|k| b[k] * v(k)).sum(),
            };
            let v = job.scale * num / den;
            if den > 0.0 && v.is_finite() {
                out[0] = real(v);
                out[last] = real(1.0);
            }
        }
        Rule::MtSat => {
            let (flip, tr) = table.split_at(3);
            let [a_pd, a_t1, a_mt] = [flip[0] * aux, flip[1] * aux, flip[2] * aux];
            let [s_pd, s_t1, s_mt] = [size(0), size(1), size(2)];
            let r1 =
                0.5 * (s_t1 * a_t1 / tr[1] - s_pd * a_pd / tr[0]) / (s_pd / a_pd - s_t1 / a_t1);
            let amp = s_pd * s_t1 * (tr[0] * a_t1 / a_pd - tr[1] * a_pd / a_t1)
                / (s_t1 * tr[0] * a_t1 - s_pd * tr[1] * a_pd);
            let delta = (amp * a_mt / s_mt - 1.0) * r1 * tr[2] - 0.5 * a_mt * a_mt;
            if r1 > 0.0 && amp > 0.0 && (delta + r1 + amp).is_finite() {
                out[0] = real(100.0 * delta);
                out[1] = real(r1);
                out[2] = real(amp);
                out[last] = real(1.0);
            }
        }
        Rule::Prf => {
            let (mut sum, mut valid) = (0.0f64, true);
            out[0] = real(0.0);
            for (k, o) in out.iter_mut().enumerate().take(e).skip(1) {
                let (mut re, mut im) = (0.0, 0.0);
                for c in 0..job.coils {
                    let (p, q) = (sample(k - 1, c), sample(k, c));
                    let (pr, pi) = (f64::from(p.re), f64::from(p.im));
                    let (qr, qi) = (f64::from(q.re), f64::from(q.im));
                    re += qr * pr + qi * pi;
                    im += qi * pr - qr * pi;
                }
                valid &= re != 0.0 || im != 0.0;
                sum += im.atan2(re);
                *o = real(job.scale * sum);
            }
            match valid {
                true => out[last] = real(1.0),
                false => out[..last].fill(NAN),
            }
        }
        Rule::Asym => {
            let (n0, n) = (table[0] as usize, table[1] as usize);
            let (i0, rest) = table[2..].split_at(n0);
            let (index, rest) = rest.split_at(n);
            let (offsets, d0) = rest.split_at(n);
            let s0 = i0.iter().map(|&i| re(i as usize)).sum::<f64>() / n0 as f64;
            let z = |j: usize| re(index[j] as usize) / s0;
            let (p, q) = (at(aux + d0[0], offsets, z), at(aux - d0[0], offsets, z));
            if s0 > 0.0 && (p + q).is_finite() {
                out[0] = real(q - p);
                out[1] = real(p);
                out[2] = real(q);
                out[last] = real(1.0);
            }
        }
    }
}

impl Ops for CpuSpace<'_> {
    fn formula(
        &self,
        job: &Formula,
        table: &<Self as super::FitOps>::Table,
        aux: Option<&Self::Weights>,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()> {
        let (y, planes) = (y.get(), planes.get_mut()?);
        let aux = aux.map(|w| w.get());
        let n = self.per_item(y.len())?;
        let hw = job.h_w;
        same("series", n, job.e * job.coils * hw)?;
        same("table", table.len(), job.len)?;
        let frames = job.e * job.coils;
        self.pixels((job.planes(), hw), planes, frames, |item, px, v| {
            let data = &y[item * n..][..n];
            let at = aux.map_or(1.0, |m| f64::from(m[(item * hw) % m.len() + px]));
            voxel(
                job,
                table,
                at,
                |k, c| data[(k * job.coils + c) * hw + px],
                v,
            );
        })
    }
}
