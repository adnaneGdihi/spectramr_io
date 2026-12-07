//! `nullspace_r2r` of `m4raw_split` (`_nullspace_split`, `coil_split_r2r.split_kspace`): per
//! slice, `ifft2c` of the coils, then in complex128 the whitened images (`W`, the derived
//! `split_whitener`, the owner's `whitener`), the unit map directions of the store's maps
//! (`unit_directions`), `s~ = W s^ / |W s^|`, one drawn null direction per slice
//! (`draw_null_direction`), the halves `m1`, `m2` and the null residual mapped back by
//! `split_whitener_inv`; cast, `fft2c`, masked.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::rng::Stream;
use super::super::sample::Array;
use super::m4raw_split::{Halves, Z, cast};
use num_complex::Complex;

const EPS: f64 = 1e-8;

/// The store's maps as complex128.
pub(super) fn as_z(maps: &Array<'static>) -> Result<Vec<Z>> {
    if let Ok(z) = maps.view::<Complex<f32>>() {
        return Ok(z
            .iter()
            .map(|c| Z::new(f64::from(c.re), f64::from(c.im)))
            .collect());
    }
    Ok(maps.view::<Complex<f64>>()?.to_vec())
}

/// `split_kspace` on every slice with one null direction each, drawn from `stream`.
pub(super) fn split<T>(
    y: &[Complex<T>],
    [s, c, h, w]: [usize; 4],
    support: &[bool],
    maps: &[Z],
    (wm, w_inv): (&[Z], &[Z]),
    angle: f64,
    stream: &Stream,
) -> Result<Halves<T>>
where
    T: FftReal + Real,
{
    let (plane, vol) = (h * w, c * h * w);
    let mut g_re = vec![0.0; s * c];
    let mut g_im = vec![0.0; s * c];
    stream.fill_normal_f64(0, &mut g_re)?;
    stream.fill_normal_f64((s * c) as u64, &mut g_im)?;
    let theta = angle.to_radians();
    let (cs, sn) = (theta.cos(), theta.sin());
    let threads = scoped_par::threads()?;
    let mut first = vec![Complex::new(T::ZERO, T::ZERO); y.len()];
    let mut second = first.clone();
    let mix = |m: &[Z], x: &[Z]| -> Vec<Z> {
        (0..c)
            .map(|i| (0..c).fold(Z::new(0.0, 0.0), |acc, j| acc + m[i * c + j] * x[j]))
            .collect()
    };
    let dot = |a: &[Z], b: &[Z]| {
        a.iter()
            .zip(b)
            .fold(Z::new(0.0, 0.0), |acc, (x, y)| acc + x.conj() * *y)
    };
    let norm = |a: &[Z]| a.iter().map(|z| z.norm().powi(2)).sum::<f64>().sqrt();
    for si in 0..s {
        let mut img = y[si * vol..(si + 1) * vol].to_vec();
        fft2c(&mut img, (h, w, 1), Dir::Inverse, threads)?;
        let m = &maps[si * vol..(si + 1) * vol];
        // `unit_directions`' fallback: the slice's coherent mean direction, else uniform.
        let mean: Vec<Z> = (0..c)
            .map(|ci| m[ci * plane..(ci + 1) * plane].iter().sum())
            .collect();
        let mean_norm = norm(&mean);
        let fallback: Vec<Z> = if mean_norm > EPS {
            mean.iter().map(|z| *z / mean_norm.max(EPS)).collect()
        } else {
            vec![Z::new(1.0 / (c as f64).sqrt(), 0.0); c]
        };
        let g: Vec<Z> = (0..c)
            .map(|ci| Z::new(g_re[si * c + ci], g_im[si * c + ci]))
            .collect();
        for p in 0..plane {
            let mp: Vec<Z> = (0..c).map(|ci| m[ci * plane + p]).collect();
            let mn = norm(&mp);
            let s_hat: Vec<Z> = if mn > EPS {
                mp.iter().map(|z| *z / mn.max(EPS)).collect()
            } else {
                fallback.clone()
            };
            let a = mix(wm, &s_hat);
            let a_norm = norm(&a);
            let st: Vec<Z> = a.iter().map(|z| *z / a_norm).collect();
            let x: Vec<Z> = (0..c)
                .map(|ci| {
                    let v = img[ci * plane + p];
                    Z::new(v.re.to_f64(), v.im.to_f64())
                })
                .collect();
            let wh = mix(wm, &x);
            let along = dot(&st, &g);
            let v: Vec<Z> = (0..c).map(|ci| g[ci] - st[ci] * along).collect();
            let v_norm = norm(&v);
            if v_norm < 1e-6 {
                return Err(Error::Value(
                    "the drawn null direction is parallel to a coil direction at some pixel; \
                     redraw with a different generator state."
                        .into(),
                ));
            }
            let v: Vec<Z> = v.iter().map(|z| *z / v_norm).collect();
            let u1: Vec<Z> = (0..c).map(|ci| st[ci] * cs + v[ci] * sn).collect();
            let u2: Vec<Z> = (0..c).map(|ci| st[ci] * sn - v[ci] * cs).collect();
            let (m1, m2) = (dot(&u1, &wh) / cs, dot(&u2, &wh) / sn);
            let (ps, pv) = (dot(&st, &wh), dot(&v, &wh));
            let r: Vec<Z> = (0..c).map(|ci| wh[ci] - st[ci] * ps - v[ci] * pv).collect();
            let residual = mix(w_inv, &r);
            for ci in 0..c {
                let scale = s_hat[ci] / a_norm;
                let i = si * vol + ci * plane + p;
                first[i] = cast(scale * m1 + residual[ci]);
                second[i] = cast(scale * m2);
            }
        }
        for half in [&mut first, &mut second] {
            let sl = &mut half[si * vol..(si + 1) * vol];
            fft2c(sl, (h, w, 1), Dir::Forward, threads)?;
            for (i, z) in sl.iter_mut().enumerate() {
                if !support[i % w] {
                    *z = Complex::new(T::ZERO, T::ZERO);
                }
            }
        }
    }
    Ok((first, second))
}
