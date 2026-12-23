//! The Look-Locker model of `irgnm_t1` on host slices, `s_t = mss - (mss + m0) exp(-t r)`, planes
//! `mss, m0, r` per item (`r` in 1/s, its real part, held to `[0, RATE_MAX]`); `qmri.cu` holds the
//! same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu::RUN;
use super::{LlMaps, LlPart, LookLocker, RATE_MAX};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use multiversion::multiversion;

/// `e^{-t r}` of one frame.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn decays(t: f64, rate: &[C32], out: &mut [C32]) {
    for (z, r) in out.iter_mut().zip(rate) {
        *z = C32::new((-(t as f32) * r.re.clamp(0.0, RATE_MAX)).exp(), 0.0);
    }
}

/// One frame of one item: `x` is read as the part says, `out` written.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn frame(part: LlPart, t: f64, point: &[C32], decay: &[C32], x: &[C32], out: &mut [C32]) {
    let hw = out.len();
    let (mss, rest) = point.split_at(hw);
    let m0 = &rest[..hw];
    for (v, z) in out.iter_mut().enumerate() {
        let e = decay[v].re;
        *z = match part {
            LlPart::Series => mss[v] - (mss[v] + m0[v]) * e,
            _ => {
                let (da, db, dr) = (x[v], x[hw + v], x[2 * hw + v].re);
                da * (1.0 - e) - db * e + (mss[v] + m0[v]) * (t as f32 * e * dr)
            }
        };
    }
}

/// `J^H` of one frame added to the planes `a, b, c`, the pixels from `from` on.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn back(
    t: f64,
    (point, from): (&[C32], usize),
    (decay, g): (&[C32], &[C32]),
    [a, b, c]: [&mut [C32]; 3],
) {
    let hw = point.len() / 3;
    let (mss, m0) = (&point[from..], &point[hw + from..]);
    for v in 0..a.len() {
        let e = decay[v].re;
        let slope = (mss[v] + m0[v]) * (t as f32 * e);
        a[v] += g[v] * (1.0 - e);
        b[v] -= g[v] * e;
        c[v].re += slope.re * g[v].re + slope.im * g[v].im;
    }
}

pub fn model(
    s: &CpuSpace,
    part: LlPart,
    job: &LookLocker,
    times: &[f64],
    (point, decay, x): (&[C32], Option<&[C32]>, &[C32]),
    out: &mut [C32],
) -> Result<()> {
    let (hw, frames) = (job.h_w, job.frames);
    same("times", times.len(), frames)?;
    let items = point.len() / (3 * hw);
    let threads = threads_for(8 * items * frames * hw, s.threads());
    let decay = match (part, decay) {
        (LlPart::Decay, _) => &[][..],
        (_, Some(d)) => {
            same("decay", d.len(), items * frames * hw)?;
            d
        }
        (_, None) => {
            return Err(Error::Runtime(
                "the Look-Locker model needs its decay".into(),
            ));
        }
    };
    if part == LlPart::Adjoint {
        same("series", x.len(), items * frames * hw)?;
        same("planes", out.len(), point.len())?;
        let mut tasks = Vec::new();
        for (item, planes) in out.chunks_mut(3 * hw).enumerate() {
            let (a, rest) = planes.split_at_mut(hw);
            let (b, c) = rest.split_at_mut(hw);
            let runs = a
                .chunks_mut(RUN)
                .zip(b.chunks_mut(RUN))
                .zip(c.chunks_mut(RUN));
            tasks.extend(
                runs.enumerate()
                    .map(|(k, ((a, b), c))| (item, k * RUN, [a, b, c])),
            );
        }
        return try_for_each_owned(tasks, threads, |(item, from, mut planes)| {
            planes.iter_mut().for_each(|p| p.fill(C32::default()));
            let point = &point[item * 3 * hw..][..3 * hw];
            for (e, &t) in times.iter().enumerate() {
                let at = (item * frames + e) * hw + from;
                let n = planes[0].len();
                let series = (&decay[at..][..n], &x[at..][..n]);
                let [a, b, c] = &mut planes;
                back(t, (point, from), series, [a, b, c]);
            }
            Ok::<(), Error>(())
        });
    }
    same("series", out.len(), items * frames * hw)?;
    if part == LlPart::Jvp {
        same("direction", x.len(), point.len())?;
    }
    let tasks: Vec<_> = out.chunks_mut(hw).enumerate().collect();
    try_for_each_owned(tasks, threads, |(k, out)| {
        let (item, e) = (k / frames, k % frames);
        let point = &point[item * 3 * hw..][..3 * hw];
        if part == LlPart::Decay {
            decays(times[e], &point[2 * hw..], out);
            return Ok::<(), Error>(());
        }
        let x = match part {
            LlPart::Jvp => &x[item * 3 * hw..][..3 * hw],
            _ => x,
        };
        frame(part, times[e], point, &decay[k * hw..][..hw], x, out);
        Ok(())
    })
}

pub fn maps(
    s: &CpuSpace,
    job: &LlMaps,
    times: &[f64],
    point: &[C32],
    coil_maps: &[C32],
    (back_scale, energy_min): (&[f64], &[f64]),
    planes: &mut [C32],
) -> Result<()> {
    let (hw, items) = (job.h_w, energy_min.len());
    same("point", point.len(), items * 3 * hw)?;
    same("planes", planes.len(), items * 4 * hw)?;
    let per_maps = job.map_frames * job.coils * hw;
    same("coil maps", coil_maps.len(), job.map_items * per_maps)?;
    let threads = threads_for(64 * point.len(), s.threads());
    let tasks: Vec<_> = planes.chunks_mut(4 * hw).enumerate().collect();
    try_for_each_owned(tasks, threads, |(item, out)| {
        let point = &point[item * 3 * hw..][..3 * hw];
        let coils = &coil_maps[(item % job.map_items) * per_maps..][..job.coils * hw];
        for v in 0..hw {
            let (mss, m0) = (point[v], point[hw + v]);
            let r = f64::from(point[2 * hw + v].re.clamp(0.0, RATE_MAX));
            let power: f64 = coils
                .iter()
                .skip(v)
                .step_by(hw)
                .map(|c| f64::from(c.norm_sqr()))
                .sum();
            let (ar, ai) = (f64::from(mss.re), f64::from(mss.im));
            let (br, bi) = (f64::from(m0.re), f64::from(m0.im));
            let mut energy = 0.0;
            for &t in times {
                let e = (-t * r).exp();
                energy += (ar - (ar + br) * e).powi(2) + (ai - (ai + bi) * e).powi(2);
            }
            // `T1 = T1* m0 / mss` (Deichmann & Haase), the real part of the ratio.
            let ratio = (br * ar + bi * ai) / (ar * ar + ai * ai);
            let t1 = 1e3 * ratio / r;
            // A NaN fails every test.
            let ok = power * energy > energy_min[item]
                && r > 0.0
                && r < f64::from(RATE_MAX)
                && t1 >= job.t1[0]
                && t1 <= job.t1[1];
            let k = back_scale[item];
            let value = |re: f64, im: f64| match ok {
                true => C32::new(re as f32, im as f32),
                false => C32::new(f32::NAN, f32::NAN),
            };
            out[v] = value(t1, 0.0);
            out[hw + v] = value(k * br, k * bi);
            out[2 * hw + v] = value(k * ar, k * ai);
            out[3 * hw + v] = C32::new(f32::from(u8::from(ok)), 0.0);
        }
        Ok::<(), Error>(())
    })
}
