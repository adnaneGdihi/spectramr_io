//! `SimulateULFFromQMaps` (`data/transforms/qmap_ulf_operator_transform.py:67`): the `(PD, T1, T2)`
//! maps `(C, X, Y, Z)` (ms) rendered through the Cartesian branch of
//! `DifferentiableULFForwardOperator` at `b0_target` into `output_image`, and when
//! `render_target` at `b0_source` into `target_image`, each a new scalar image with the identity
//! affine. Per render, on the owner's `(Z, C, X, Y)` planes: power-law transport and the Ernst
//! signal (`degrade::Ernst`, shared with `field_contrast`), `fft2c` (`kernels::fft`), thermal
//! complex normals of std `thermal_scale / b0^1.75`, the EMI readout tones at `f 0.03` px with the
//! owner's absolute amplitudes (`degrade::{tone_table, add_tones}`, shared with `emi`), then
//! `|ifft2c|`. GNL has no coefficients here (a no-op, as the owner); the Maxwell phase is exactly 0
//! for the operator the transform builds, and any other is refused by name.
//!
//! Maps are cast as the owner's `working` (complex and float16 raise its errors); float64 maps are
//! computed in float32 (the owner computes stage 1 in float64 and narrows to complex64 before the
//! FFT). Equivalence given the owner's draws: within `ULF_RTOL` 1e-6 of each render's peak (the
//! FFT pair, libm against SLEEF, the tone `einsum`'s order), parity test. Draws
//! (`qmap_ulf_draws`): Philox streams keyed as the owner's `per_sample_generator`
//! `(run_seed, file_id, slice_index)`, equal in distribution only; for parity, per render, the
//! owner's real and imaginary normals `(Z, C, X Y)` and tone uniforms `(Z, X J + C J)` replay as
//! `SimulateULFFromQMaps.draws` (built by `ulf_spec`). The
//! owner records no draw, nor does the stage. The elementwise steps run in parallel over planes
//! and the FFT is threaded; the bytes do not depend on the thread count.
//! Peak memory: the three maps in float32, one complex render `(Z, C, X, Y)` and its magnitude.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::super::degrade::{C32, Ernst, add_tones, tone_table};
use super::super::super::kernels::fft::{Dir, fft2c};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::Array;
use super::super::super::sample::geometry::IDENTITY;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::promote::{Work, working};
use super::super::stage::{ItemDesc, Published, Stage, StageCtx};
use super::qmap_ulf_draws::{Noise, UlfDraws};
use std::borrow::Cow;

pub const NAME: &str = "simulate_ulf_from_qmaps";
pub(crate) const CLASS: &str = "SimulateULFFromQMaps";
pub(crate) const T1_MS: (f64, f64) = (20.0, 20_000.0);
/// The operator's Cartesian readout duration (s) when no time vector is given.
pub(crate) const T_READ: f32 = 0.03;

pub struct QmapUlf {
    pub b0_source: f64,
    pub b0_target: f64,
    /// `rho_map`, `t1_map`, `t2_map`.
    pub maps: [String; 3],
    pub output_image: String,
    pub render_target: bool,
    pub target_image: String,
    pub beta: f64,
    pub gamma_t2: f64,
    pub tr: f64,
    pub te: f64,
    pub alpha: f64,
    pub enable_noise: bool,
    pub enable_emi: bool,
    /// `enable_maxwell` with a concomitant phase that is not exactly 0 (refused).
    pub maxwell: bool,
    pub thermal_scale: f64,
    /// `(frequency Hz, amplitude)` of each EMI tone.
    pub emi: Vec<(f64, f64)>,
    pub run_seed: Option<i64>,
}

/// `working(map)`: its values in float32 (the owner's errors for complex and held dtypes).
fn map_values<'a>(a: &'a Array<'_>) -> Result<Cow<'a, [f32]>> {
    let dt = a.dtype();
    if dt.is_complex() {
        return Err(Error::Type(format!(
            "{CLASS} is defined on real data and got torch.{}; take the magnitude or split real \
             and imaginary parts first",
            dt.name()
        )));
    }
    if matches!(dt, DType::F16 | DType::BF16) {
        return Err(Error::Type(format!(
            "{CLASS} computes in float32 or float64 and got torch.{}, a held precision. A loader \
             chain lifts held data at its entry; called on its own, lift it first.",
            dt.name()
        )));
    }
    match working(dt, a.bytes(), false)? {
        Work::F32(v) => Ok(v),
        Work::F64(v) => Ok(Cow::Owned(v.iter().map(|&x| x as f32).collect())),
    }
}

/// `t1[t1 > 0].median()` (torch's lower middle value), `None` when no value is positive.
fn median_positive(t1: &[f32]) -> Option<f32> {
    let mut p: Vec<f32> = t1.iter().copied().filter(|&v| v > 0.0).collect();
    if p.is_empty() {
        return None;
    }
    let k = (p.len() - 1) / 2;
    Some(*p.select_nth_unstable_by(k, f32::total_cmp).1)
}

impl QmapUlf {
    fn check(&self, s: &Subject<'_>) -> Result<()> {
        if self.maxwell {
            return Err(Error::Value(format!(
                "{CLASS} on the plane serves enable_maxwell only where the operator's \
                 concomitant phase is exactly 0 (gz = 0, no slice offset); this one is not"
            )));
        }
        let missing: Vec<&str> = (self.maps.iter().map(String::as_str))
            .filter(|k| !s.contains(k))
            .collect();
        if !missing.is_empty() {
            let [r, t1, t2] = &self.maps;
            return Err(Error::Value(format!(
                "{CLASS} renders from quantitative maps and the subject is missing {}. It \
                 requires '{r}', '{t1}' and '{t2}' -- which dataset_type: quantitative emits by \
                 name. Available keys: {}.",
                pyrepr::list(&missing),
                pyrepr::list(&s.sorted_keys())
            )));
        }
        Ok(())
    }

    /// One render at `b0` of the `(Z, C, X, Y)` maps: `|ifft2c(fft2c(Mxy) + noise)|`, each
    /// elementwise step parallel over planes.
    fn render(
        &self,
        maps: &[Vec<f32>; 3],
        dims: [usize; 4],
        b0: f64,
        noise: Option<&Noise<'_>>,
        t: usize,
    ) -> Result<Vec<f32>> {
        let [z, c, h, w] = dims;
        let hw = h * w;
        let tp = threads_for(z * c * hw * 8, t);
        let ratio = b0 as f32 / self.b0_source as f32;
        let (beta, gamma, tr, te) = (self.beta, self.gamma_t2, self.tr, self.te);
        let e = Ernst::new(ratio, beta, gamma, tr, te, self.alpha);
        let mut k = vec![C32::new(0.0, 0.0); z * c * hw];
        try_for_each_run(&mut k, hw, tp, |first, run| -> Result<()> {
            let at = first * hw;
            for (i, v) in run.iter_mut().enumerate() {
                let q = at + i;
                *v = C32::new(e.mxy(maps[0][q], maps[1][q], maps[2][q]), 0.0);
            }
            Ok(())
        })?;
        fft2c(&mut k, (h, w, 1), Dir::Forward, t)?;
        if let Some(noise) = noise {
            let sigma = (self.thermal_scale / b0.powf(1.75)) as f32;
            let j = if self.enable_emi { self.emi.len() } else { 0 };
            let pos: Vec<f32> = self.emi.iter().map(|&(f, _)| f as f32 * T_READ).collect();
            let amp: Vec<f32> = self.emi.iter().map(|&(_, a)| a as f32).collect();
            let mut tone = Vec::with_capacity(j * w);
            tone_table(&pos[..j], w, &mut tone);
            let per = (h + c) * j;
            try_for_each_run(&mut k, hw, tp, |first, run| -> Result<()> {
                let (mut tmp, mut re, mut im) =
                    (Vec::with_capacity(j), vec![0.0; hw], vec![0.0; hw]);
                for (q, plane) in run.chunks_mut(hw).enumerate() {
                    let p = first + q;
                    let u = noise.plane(p * hw, &mut re, &mut im)?;
                    for ((v, a), b) in plane.iter_mut().zip(u.0).zip(u.1) {
                        *v += C32::new(sigma * a, sigma * b);
                    }
                    if j > 0 {
                        let r = &noise.uniforms()[(p / c) * per..(p / c + 1) * per];
                        add_tones(plane, (h, w, j), p % c, r, &amp[..j], &tone, 1.0, &mut tmp);
                    }
                }
                Ok(())
            })?;
        }
        fft2c(&mut k, (h, w, 1), Dir::Inverse, t)?;
        let mut mag = vec![0f32; k.len()];
        try_for_each_run(&mut mag, hw, tp, |first, run| -> Result<()> {
            let src = &k[first * hw..][..run.len()];
            run.iter_mut()
                .zip(src)
                .for_each(|(m, v)| *m = crate::kernels::math::Real::hypot(v.re, v.im));
            Ok(())
        })?;
        Ok(mag)
    }
}

impl Stage for QmapUlf {
    /// A render is a new image, whose affine is the identity.
    fn publish(&self, _: &ItemDesc<'_>) -> Result<Published> {
        let target = self.render_target.then_some(&self.target_image);
        let renders = [&self.output_image].into_iter().chain(target);
        Ok(Published {
            affines: renders.map(|n| (n.clone(), IDENTITY)).collect(),
            entries: Vec::new(),
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.check(s)?;
        let img = |k: &str| s.image(k).map(|i| i.data());
        let sh = img(&self.maps[1])?.shape().to_vec();
        for m in &self.maps {
            if img(m)?.shape() != sh {
                return Err(Error::Value(format!(
                    "{CLASS} on the plane needs the three maps in one shape; '{m}' is {}, '{}' {}",
                    pyrepr::shape(img(m)?.shape()),
                    self.maps[1],
                    pyrepr::shape(&sh)
                )));
            }
        }
        let [c, x, y, z] = [sh[0], sh[1], sh[2], sh[3]];
        let t = ctx.threads;
        let mut maps: [Vec<f32>; 3] = Default::default();
        for (o, m) in maps.iter_mut().zip(&self.maps) {
            let v = map_values(img(m)?)?;
            *o = vec![0.0; v.len()];
            permute_threads(&v, &[c, x, y, z], &[3, 0, 1, 2], o, t)?;
        }
        if let Some(m) = median_positive(&maps[1]) {
            let m = f64::from(m);
            if !(T1_MS.0..=T1_MS.1).contains(&m) {
                return Err(Error::Value(format!(
                    "{CLASS} expects '{}' in milliseconds; its median is {}, outside [{}, {}]. A \
                     median below 10 means seconds (multiply by 1000); a median at or below 1 \
                     means the maps were normalized -- set quantitative.units to 'physical', \
                     because the operator's exponentials are not scale-free and a normalized map \
                     renders a plausible but wrong image.",
                    self.maps[1],
                    pyrepr::general(m, 4),
                    pyrepr::float(T1_MS.0),
                    pyrepr::float(T1_MS.1)
                )));
            }
        }
        let st = StageCtx::per_sample_stream(s, NAME, self.run_seed, None)?;
        let given: Option<Vec<UlfDraws>> = ctx
            .replayed_as::<Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>>(CLASS, "draws", 0)?
            .map(|v| (v.into_iter().map(|(re, im, u)| UlfDraws { re, im, u })).collect());
        if self.enable_noise && given.is_none() {
            ctx.open(CLASS)?;
        }
        let n = c * x * y * z;
        let nu = if self.enable_emi {
            z * (x + c) * self.emi.len()
        } else {
            0
        };
        let dims = [z, c, x, y];
        let mut fields = vec![(self.output_image.clone(), self.b0_target)];
        if self.render_target {
            fields.push((self.target_image.clone(), self.b0_source));
        }
        let mut out = Vec::with_capacity(fields.len());
        for (r, (key, b0)) in fields.into_iter().enumerate() {
            let noise = if self.enable_noise {
                Some(Noise::of(given.as_deref(), st, r, n, nu)?)
            } else {
                None
            };
            let v = self.render(&maps, dims, b0, noise.as_ref(), t)?;
            let mut back = vec![0f32; n];
            permute_threads(&v, &[z, c, x, y], &[1, 2, 3, 0], &mut back, t)?;
            out.push((key, Array::owned(&sh, back)?));
        }
        for (key, a) in out {
            let image = Image::new(a, None, Kind::Scalar, Domain::Image)?;
            s.insert(key, Entry::Image(image));
        }
        s.request_sync();
        Ok(())
    }
}
