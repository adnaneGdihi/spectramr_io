//! D70 `field_contrast` (`catalogue/field_contrast.py`, family vii): `y = x S(B_t) / S(B_s)` voxel-wise,
//! `S` the stage-1 signal of `DifferentiableULFForwardOperator` with `PD = 1` (power-law transport
//! `T1 (B_t / B_s)^β`, `T2 (B_t / B_s)^γ`, then the Ernst equation), taken as the owner takes it:
//! `|ifft2c(fft2c(M))|` per `(sample, coil)` plane; ratio 1 where `T1` or `T2` is not positive.
//! `B_t = B_s (floor / B_s)^θ`. Then each sample is scaled so its `Σ |y|` over `x`'s support
//! (`|x| > 0.1 max |x|`) equals `Σ |x|` there.
//!
//! Inputs `qmaps.t1`, `qmaps.t2` (ms) and `qmaps.pd` (shape-checked, cancels), each `(B or 1, C or
//! 1, H, W)` as the owner's `_maps`. No draws. θ = 0 returns `x`, after every check. A real image
//! stays real and keeps its sign (the owner multiplies it as it is; `|v|` is its support key).
//! Equivalence: the owner's float32 order; `exp`, `sin`, `cos` libm against SLEEF (`powf` is libm
//! in both), the FFT pair and the two support sums (float64 here, torch's float32 cascade): the
//! ratio's error is the FFT pair's of the plane's peak signal, relative to the voxel's signal.
//! Peak memory: two complex signal planes per map plane (`2 B C' H W`, `C'` 1 or C) and the
//! support mask `N` bytes.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::refusal::{Class, Refusal};
use super::super::core::scoped_par;
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{
    magnitude_threads, map_chunks, mul_field_threads, try_for_chunks,
};
use super::super::kernels::select::peak_abs;
use super::kspace::fft2c;
use super::op_read::retired_repr;
use super::{C32, Ctx, DataMut};

const AXIS: &str = "field_contrast";
const MAPS: [&str; 3] = ["qmaps.t1", "qmaps.t2", "qmaps.pd"];

/// An option as given, with its `shown` text at the owner's default.
type Given = (Option<Meta>, String);

super::op::opts!(Core FieldContrast = "field_contrast" by field_contrast {
    b0_T: Given = opt_raw_shown(3.0),
    tr_ms: Given = opt_raw_shown(500.0),
    te_ms: Given = opt_raw_shown(14.0),
    ti_ms: Option<Meta> = opt_raw(),
    fa_deg: Given = opt_raw_shown(90.0),
    sequence: String = opt_str("spoiled_gre"),
    beta: Given = opt_raw_shown(0.35),
    gamma_t2: Given = opt_raw_shown(0.05),
    floor_field_T: Given = opt_raw_shown(0.05),
});

/// `_positive`: a finite number above zero. Its texts are this owner's, apart from
/// `core::error::positive` and `flow::positive`.
fn positive(name: &str, (raw, shown): &Given, default: f64) -> Result<f64> {
    let refuse = |what: &str| {
        let text = format!("{AXIS}: {name} {what}, got {shown}");
        Error::from(Refusal::owner(Class::Value, text))
    };
    let v = match raw {
        None => default,
        Some(Meta::Float(v)) if v.is_finite() => *v,
        Some(Meta::Int(v)) => *v as f64,
        Some(_) => return Err(refuse("must be a finite number")),
    };
    if v <= 0.0 {
        return Err(refuse("must be > 0"));
    }
    Ok(v)
}

/// [`positive`], `default` when absent or `None`.
fn positive_or(name: &str, given: &Given, default: f64) -> Result<f64> {
    match given.0 {
        None | Some(Meta::None) => Ok(default),
        _ => positive(name, given, default),
    }
}

/// `_alpha`: the flip angle in radians (`math.radians`).
fn flip(o: &FieldContrast) -> Result<f64> {
    let seq = o.sequence.as_str();
    let gre = match seq {
        "spoiled_gre" => true,
        "spin_echo" => false,
        _ => {
            return Err(Error::Value(format!(
                "{AXIS}: sequence {} is not described by the Ernst equation of the ULF forward \
                 operator; supported: ['spin_echo', 'spoiled_gre'] (inversion, echo-train, bSSFP \
                 and EPI signals need their own equations)",
                retired_repr(&Meta::Str(seq.to_owned()))
            )));
        }
    };
    if matches!(o.fa_deg.0, None | Some(Meta::None)) {
        return Ok(std::f64::consts::PI / 2.0);
    }
    let fa = positive("fa_deg", &o.fa_deg, 90.0)?;
    if fa > 180.0 {
        return Err(Error::Value(format!(
            "{AXIS}: fa_deg must be <= 180, got {}",
            o.fa_deg.1
        )));
    }
    if !gre && fa != 90.0 {
        return Err(Error::Value(format!(
            "{AXIS}: {seq} is a 90 degree sequence, got fa_deg={}",
            retired_repr(&Meta::Float(fa))
        )));
    }
    Ok(fa * (std::f64::consts::PI / 180.0))
}

/// The maps' channel extent after `_maps`' checks: 1, or C when a map varies over the coils.
fn check_maps(ctx: &Ctx) -> Result<usize> {
    let [b, c, h, w] = ctx.shape;
    if MAPS.iter().all(|m| ctx.inputs.get(m).is_none()) {
        return Err(Error::Value(format!(
            "degradation '{AXIS}' requires input qmaps but none was given"
        )));
    }
    if ctx.inputs.get(MAPS[0]).is_none() || ctx.inputs.get(MAPS[1]).is_none() {
        return Err(Error::Value(format!(
            "{AXIS}: qmaps must be a mapping with 't1' and 't2' in ms"
        )));
    }
    let mut cm = 1;
    for name in MAPS {
        let Some(m) = ctx.inputs.get(name) else {
            continue;
        };
        let s = &m.shape;
        if !(s.len() == 4 && [1, b].contains(&s[0]) && [1, c].contains(&s[1]) && s[2..] == [h, w]) {
            let dims: Vec<String> = s.iter().map(usize::to_string).collect();
            return Err(Error::Value(format!(
                "{AXIS}: qmaps['{}'] must be (B|1, C|1, ...) with spatial shape ({h}, {w}), got \
                 torch.Size([{}])",
                &name[6..],
                dims.join(", ")
            )));
        }
        if name != MAPS[2] && s[1] > 1 {
            cm = c;
        }
    }
    Ok(cm)
}

/// torch's `clamp(min=lo)`: NaN stays NaN.
fn clamp_min(v: f32, lo: f32) -> f32 {
    if v < lo { lo } else { v }
}

/// Stage 1 of `DifferentiableULFForwardOperator` at one field ratio: the power-law transport
/// factors `ratio^β`, `ratio^γ` and the Ernst constants, in the owner's float32.
pub struct Ernst {
    r1: f32,
    r2: f32,
    sin_a: f32,
    cos_a: f32,
    ntr: f32,
    nte: f32,
}

impl Ernst {
    pub fn new(ratio: f32, beta: f64, gamma: f64, tr: f64, te: f64, alpha: f64) -> Self {
        Ernst {
            r1: ratio.powf(beta as f32),
            r2: ratio.powf(gamma as f32),
            sin_a: (alpha as f32).sin(),
            cos_a: (alpha as f32).cos(),
            ntr: -tr as f32,
            nte: -te as f32,
        }
    }

    /// `ernst_magnetization(rho, T1 r1, T2 r2)`: `(rho sin α)(1 - E1) / max(1 - cos α E1, 1e-8) E2`,
    /// `E = exp((1 / max(T, 1e-3)) (-TR))` as torch's `-tr / t1`.
    #[inline]
    pub fn mxy(&self, rho: f32, t1: f32, t2: f32) -> f32 {
        let (a, b) = (clamp_min(t1 * self.r1, 1e-3), clamp_min(t2 * self.r2, 1e-3));
        let (e1, e2) = (((1.0 / a) * self.ntr).exp(), ((1.0 / b) * self.nte).exp());
        let num = rho * self.sin_a * (1.0 - e1);
        let den = clamp_min(1.0 - self.cos_a * e1, 1e-8);
        (num / den) * e2
    }
}

/// `|ifft2c(fft2c(Mxy))|` of every plane of the maps under `e` (`PD = 1`).
fn signal(e: &Ernst, t1: &[f32], t2: &[f32], h: usize, w: usize, t: usize) -> Result<Vec<f32>> {
    let mut m = vec![C32::new(0.0, 0.0); t1.len()];
    try_for_chunks(&mut m, t, |at, m| {
        let (a, b) = (&t1[at..at + m.len()], &t2[at..at + m.len()]);
        for ((z, &a), &b) in m.iter_mut().zip(a).zip(b) {
            *z = C32::new(e.mxy(1.0, a, b), 0.0);
        }
        Ok(())
    })?;
    fft2c(&mut m, (h, w, 1), Dir::Forward, t)?;
    fft2c(&mut m, (h, w, 1), Dir::Inverse, t)?;
    let mut s = vec![0f32; m.len()];
    magnitude_threads(&m, &mut s, t)?;
    Ok(s)
}

fn field_contrast(o: &FieldContrast, ctx: &Ctx, out: DataMut) -> Result<()> {
    let b_src = positive("b0_T", &o.b0_T, 3.0)?;
    let floor = positive("floor_field_T", &o.floor_field_T, 0.05)?;
    if b_src <= floor {
        return Err(Error::Value(format!(
            "{AXIS}: b0_T must exceed {} T, got {}",
            retired_repr(&Meta::Float(floor)),
            o.b0_T.1
        )));
    }
    if !matches!(o.ti_ms, None | Some(Meta::None)) {
        return Err(Error::Value(format!(
            "{AXIS}: ti_ms is not read; the operator has no inversion signal"
        )));
    }
    let (tr, te) = (
        positive_or("tr_ms", &o.tr_ms, 500.0)?,
        positive_or("te_ms", &o.te_ms, 14.0)?,
    );
    if te >= tr {
        return Err(Error::Value(format!(
            "{AXIS}: te_ms={} must be < tr_ms={}",
            retired_repr(&Meta::Float(te)),
            retired_repr(&Meta::Float(tr))
        )));
    }
    let alpha = flip(o)?;
    let (beta, gamma) = (
        positive("beta", &o.beta, 0.35)?,
        positive("gamma_t2", &o.gamma_t2, 0.05)?,
    );
    let cm = check_maps(ctx)?;
    if ctx.theta == 0.0 {
        return Ok(());
    }
    let [b, _, h, w] = ctx.shape;
    let t = ctx.threads;
    let get = |name| {
        ctx.inputs
            .get(name)
            .expect("checked")
            .broadcast(AXIS, [b, cm, h, w])
    };
    let (t1, t2) = (get(MAPS[0])?, get(MAPS[1])?);
    let b_tgt = b_src * (floor / b_src).powf(ctx.theta);
    let at = |b0: f64| Ernst::new(b0 as f32 / b_src as f32, beta, gamma, tr, te, alpha);
    let (s_tgt, s_src) = (
        signal(&at(b_tgt), &t1, &t2, h, w, t)?,
        signal(&at(b_src), &t1, &t2, h, w, t)?,
    );
    let mut ratio = vec![0f32; t1.len()];
    try_for_chunks(&mut ratio, t, |at, r| {
        for (k, r) in r.iter_mut().enumerate() {
            let i = at + k;
            *r = match t1[i] > 0.0 && t2[i] > 0.0 {
                true => s_tgt[i] / clamp_min(s_src[i], f32::MIN_POSITIVE),
                false => 1.0,
            };
        }
        Ok(())
    })?;
    match out {
        DataMut::Complex(o) => rescale(ctx, o, &ratio, |z, d| magnitude_threads(z, d, t)),
        DataMut::Real(o) => rescale(ctx, o, &ratio, |x, d| {
            d.iter_mut().zip(x).for_each(|(d, v)| *d = v.abs());
            Ok(())
        }),
    }
}

/// `x` times the ratio (`(B, C', H, W)`, `C'` 1 or C), then each sample scaled so its `Σ |y|` over
/// `x`'s support (`|x| > 0.1 max |x|`) equals `Σ |x|` there. `mags` fills `|v|` (one SIMD pass, the
/// per-element `abs`'s values); the sums are [`masked_sum`]'s, so any thread count agrees.
fn rescale<T: Elem>(
    ctx: &Ctx,
    buf: &mut [T],
    ratio: &[f32],
    mags: impl Fn(&[T], &mut [f32]) -> Result<()>,
) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    let (per, t) = ((c * h * w).max(1), ctx.threads);
    let mut support = vec![0u8; buf.len()];
    let mut mag = vec![0f32; buf.len()];
    mags(buf, &mut mag)?;
    let mut sum_x = Vec::new();
    for (a, m) in mag.chunks(per).zip(support.chunks_mut(per)) {
        let cut = 0.1f32 * peak_abs(a, |v| v, 0.0);
        map_chunks(a, m, t, |a, m| {
            m.iter_mut()
                .zip(a)
                .for_each(|(m, &a)| *m = u8::from(a > cut));
        })?;
        sum_x.push(masked_sum(a, m, t)? as f32);
    }
    mul_field_threads(None, ratio, h * w, buf, t)?;
    mags(buf, &mut mag)?;
    for ((z, m), (a, &sx)) in buf
        .chunks_mut(per)
        .zip(support.chunks(per))
        .zip(mag.chunks(per).zip(&sum_x))
    {
        let scale = sx / clamp_min(masked_sum(a, m, t)? as f32, f32::MIN_POSITIVE);
        try_for_chunks(z, t, |_, z| {
            z.iter_mut().for_each(|v| *v = v.scale(scale));
            Ok(())
        })?;
    }
    Ok(())
}

/// `Σ a m` in float64, block by fixed block then over the blocks: the same at any thread count.
fn masked_sum(a: &[f32], m: &[u8], threads: usize) -> Result<f64> {
    let mut parts = vec![0f64; a.len().div_ceil(SUM_BLOCK)];
    scoped_par::try_for_each_run(&mut parts, 1, threads, |first, run| -> Result<()> {
        for (k, p) in run.iter_mut().enumerate() {
            let at = (first + k) * SUM_BLOCK;
            let (a, m) = (&a[at..a.len().min(at + SUM_BLOCK)], &m[at..]);
            *p = a
                .iter()
                .zip(m)
                .map(|(&a, &m)| f64::from(a * f32::from(m)))
                .sum();
        }
        Ok(())
    })?;
    Ok(parts.iter().sum())
}

const SUM_BLOCK: usize = 4096;
