//! RF interference on 2-D k-space (family ii): D32 `emi` ([`emi`], below) and the registry's D15
//! `spike`
//! (`slice2d/noise.py::_delegate_spike` → `digital_twin/rf_interference.py::_add_kspace_spikes`),
//! here [`spike_noise`]. Not torchio's `Spike` (`transforms/kspace.rs::spike` sets a few drawn
//! positions to the spectrum's peak times an intensity); the two share only the FFT.
//!
//! Per sample, a `(ky, kx)` position is hit when its uniform is below `p` (shared by every coil,
//! one event in time); each coil then gains `sqrt(-2 ln u1) exp(2πi u2) / sqrt(2) · rms · 5`,
//! `rms` the sample's k-space RMS over its coils floored at 1e-8, `u1` floored at 1e-12.
//! `p = θ max_probability` (default 0.05), or the `probability` override, which ignores θ and may
//! not be combined with a changed `max_probability`.
//!
//! Draws: `rand`, `n + 2 C n` uniforms per sample (`n = H W`): the hit test, then `u1` and `u2`
//! per coil. The owner draws them from torch's global generator under `rng_scope`; natively they
//! are the call's stream at that layout, so a hit at θ is a hit at every higher θ (nested), with
//! the same value. Only the hit positions' `u1`, `u2` are read. No hit returns the complexified
//! `x`, where the owner rounds through the FFT pair. Equivalence given the owner's draws: the
//! RMS is a float64 sum and `ln`, `cos`, `sin`, `sqrt` libm (SLEEF in torch), within `FFT_RTOL`.
//! Peak memory: in place, plus `n` hit uniforms per sample and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elementwise::mul_real;
use super::draws::{Kind, Src};
use super::kspace::{Steps, centred_freqs, cis, fft2c, planes};
use super::noise::{add_scaled, floor_at, sample_rms, sample_rms_floor};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};
use multiversion::multiversion;

/// `spike_amplitude`, the spike stage's default (`simulate_spike_noise`).
pub(crate) const AMPLITUDE: f32 = 5.0;

super::op::opts!(Complex SpikeNoise = "spike" by spike_noise {
    max_probability: f64 = opt(0.05),
    probability: Option<f64> = opt_given(),
});
super::op::numbers!(Complex Emi = "emi" by emi { n_tones = 4.0, max_amp_ratio = 0.3 });

/// D15's hit probability: `f32(θ max_probability)`, or the `probability` override.
pub(crate) fn spike_p(o: &SpikeNoise, ctx: &Ctx) -> Result<f32> {
    let (over, endpoint) = (
        ("probability", o.probability),
        ("max_probability", o.max_probability),
    );
    let (given, max_p) = endpoint_override("spike", over, endpoint, 0.05)?;
    Ok(given.unwrap_or(ctx.theta * max_p) as f32)
}

pub(super) fn spike_noise(o: &SpikeNoise, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let p = spike_p(o, ctx)?;
    let [b, c, h, w] = ctx.shape;
    let n = h * w;
    let per = n + 2 * c * n;
    let u = ctx.draw("rand", Kind::Uniform, b, per)?;
    let hits = spike_hits(&u, b, per, n, p)?;
    if hits.iter().all(Vec::is_empty) {
        return Ok(Applied::Done);
    }
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    let scales = spike_scales(buf, c * n, &hits, ctx.threads)?;
    // Planes in parallel: the hit loop of one plane is sparse and reads its draws by counter.
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, k, _| {
        let s = p / c;
        add_spikes(k, &hits[s], &u, (s, p % c, c), scales[s])
    })?;
    Ok(Applied::Computed)
}

/// Per sample, the positions of its `n` whose uniform (first `n` of its `per` draws) is below `p`.
pub(crate) fn spike_hits(
    u: &Src,
    b: usize,
    per: usize,
    n: usize,
    p: f32,
) -> Result<Vec<Vec<usize>>> {
    let mut hit = vec![0f32; n];
    (0..b)
        .map(|s| {
            u.fill(s * per, &mut hit)?;
            Ok((0..n).filter(|&i| hit[i] < p).collect())
        })
        .collect()
}

/// Each hit sample's spike scale, `AMPLITUDE` times its k-space RMS (`len` values per sample).
pub(crate) fn spike_scales(
    k: &[C32],
    len: usize,
    hits: &[Vec<usize>],
    threads: usize,
) -> Result<Vec<f32>> {
    k.chunks(len)
        .zip(hits)
        .map(|(k, at)| {
            Ok(if at.is_empty() {
                0.0
            } else {
                sample_rms(k, len, threads)?[0] * AMPLITUDE
            })
        })
        .collect()
}

/// Coil `coil` of sample `s`'s k-space `k` plus its spike at every position of `hits`.
pub(crate) fn add_spikes(
    k: &mut [C32],
    hits: &[usize],
    u: &Src,
    (s, coil, c): (usize, usize, usize),
    scale: f32,
) -> Result<()> {
    let (two_pi, root2) = (
        std::f64::consts::TAU as f32,
        std::f64::consts::SQRT_2 as f32,
    );
    let n = k.len();
    let base = s * (n + 2 * c * n) + n;
    let mut one = [0f32; 1];
    for &i in hits {
        u.fill(base + coil * n + i, &mut one)?;
        let u1 = floor_at(one[0], 1e-12);
        u.fill(base + (c + coil) * n + i, &mut one)?;
        let t = one[0] * two_pi;
        let v = mul_real(cis(t), (-2.0 * u1.ln()).sqrt()) / root2;
        add_scaled(&mut k[i], v, None, scale);
    }
    Ok(())
}

/// D32 `emi` (`infrastructure/physics/emi_degradation.py`): `J = n_tones` narrowband readout
/// tones added to centred k-space. Tone `j` sits `p_j = (u_j - 0.5) f32(0.9 W)` columns from the
/// readout centre, `exp(-2πi p_j kx)`, with weight `a_j exp(i (2π l[b, ky, j] + 2π c[b, c, j]))`
/// per line and coil, `a = (0.5 + 0.5 v) / |0.5 + 0.5 v|`; the sum is scaled by
/// `f32(θ max_amp_ratio) rms`, `rms` the sample's k-space RMS (not floored, as the owner's).
/// Draws: `pos` and `amp`, `J` uniforms per call, then `rows`, `H J + C J` per sample (the owner's
/// order on its one generator); natively the stream at those counters, so the field is one
/// realisation scaled by θ (nested). θ = 0 returns the complexified `x` (the owner rounds through
/// the FFT pair). Equivalence given the owner's draws: the tone sum in order over `j` where torch
/// runs a complex `einsum`, `FFT_RTOL`. Peak memory: in place, plus the `J W` complex tone table,
/// the `B (H + C) J` float32 row draws (both refused with a named error when they cannot be
/// allocated), `J` complex weights per plane and the FFT's per-thread tiles.
fn emi(o: &Emi, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    match emi_plan(o, ctx)? {
        Some(t) => add_planned_tones(ctx, buf, &t),
        None => Ok(Applied::Done),
    }
}

/// Readout tones apart from the device that adds them: `j` tones with normalised amplitudes `a`,
/// their `[J, W]` table, the RMS ratio and the per-sample row draws (`per` each).
pub(crate) struct Tones<'a> {
    pub j: usize,
    pub a: Vec<f32>,
    pub tone: Vec<C32>,
    pub ratio: f64,
    pub u: Src<'a>,
    pub per: usize,
}

/// D32's tones after the owner's checks; `None` at θ = 0 (the complexified `x`).
pub(crate) fn emi_plan<'a>(o: &Emi, ctx: &Ctx<'a>) -> Result<Option<Tones<'a>>> {
    let tones = o.n_tones;
    if tones.fract() != 0.0 {
        return Err(Error::Type(format!(
            "n_tones must be an integer; got {tones:?}"
        )));
    }
    if tones < 1.0 {
        return Err(Error::Value(format!("n_tones must be >= 1; got {tones}.")));
    }
    let ratio = ctx.theta * o.max_amp_ratio;
    let j = tones as usize;
    let [b, c, h, w] = ctx.shape;
    let sizes = (h.checked_add(c).and_then(|n| n.checked_mul(j)))
        .zip(j.checked_mul(w))
        .filter(|&(per, _)| {
            j.checked_mul(2)
                .and_then(|a| per.checked_mul(b)?.checked_add(a))
                .is_some()
        });
    let Some((per, table)) = sizes else {
        return Err(Error::Value(format!(
            "emi: n_tones={tones} overflows the draws of {b} samples of {c} x {h} x {w}"
        )));
    };
    let pos = ctx.draw("pos", Kind::Uniform, 1, j)?;
    let amp = ctx.draw_at("amp", Kind::Uniform, 1, j, j, j)?;
    let u = ctx.draw_at("rows", Kind::Uniform, b, per, per, 2 * j)?;
    if ratio == 0.0 {
        return Ok(None);
    }
    let (a, tone) = tone_weights(Place::Drawn(&pos, &amp, j), w, table, b * per)?;
    Ok(Some(Tones {
        j,
        a,
        tone,
        ratio,
        u,
        per,
    }))
}

/// Where the tones sit: `emi`'s `J` drawn positions and amplitudes, or one tone at a position.
enum Place<'s, 'a> {
    Drawn(&'s Src<'a>, &'s Src<'a>, usize),
    At(f32),
}

/// The twin's `rf_zipper` (`rf_interference.simulate_rf_zipper`): one tone at
/// `f32((location - 0.5) W)` px, unit amplitude, `rms_ratio = intensity θ`, on [`emi`]'s tone
/// kernel; draws `rows`, `H + C` uniforms per sample (the owner's `per_sample_rand`). `None` at
/// a zero ratio.
pub(crate) fn zipper_plan<'a>(
    ctx: &Ctx<'a>,
    location: f64,
    intensity: f64,
) -> Result<Option<Tones<'a>>> {
    let [b, c, h, w] = ctx.shape;
    let u = ctx.draw("rows", Kind::Uniform, b, h + c)?;
    let ratio = intensity * ctx.theta;
    if ratio == 0.0 {
        return Ok(None);
    }
    let at = Place::At(((location - 0.5) * w as f64) as f32);
    let (a, tone) = tone_weights(at, w, w, b * (h + c))?;
    Ok(Some(Tones {
        j: 1,
        a,
        tone,
        ratio,
        u,
        per: h + c,
    }))
}

/// `add_readout_tones`' amplitudes (normalised) and tone table; `table` and `rows` are the
/// buffers that grow with the tone count, refused with a named error when they cannot be had.
fn tone_weights(place: Place, w: usize, table: usize, rows: usize) -> Result<(Vec<f32>, Vec<C32>)> {
    let tones = match place {
        Place::Drawn(.., j) => j,
        Place::At(_) => 1,
    };
    let too_big = |what: &str, n: usize| {
        Error::Value(format!(
            "emi: n_tones={tones} needs {n} {what}, more than can be allocated"
        ))
    };
    let mut tone: Vec<C32> = Vec::new();
    tone.try_reserve_exact(table)
        .map_err(|_| too_big("tone values", table))?;
    let mut probe: Vec<f32> = Vec::new();
    probe
        .try_reserve_exact(rows)
        .map_err(|_| too_big("row draws", rows))?;
    drop(probe);
    let (p, mut a) = match place {
        Place::Drawn(pos, amp, _) => {
            let span = (0.9 * w as f64) as f32;
            let p: Vec<f32> = pos.sample(0)?.iter().map(|&v| (v - 0.5) * span).collect();
            let a: Vec<f32> = amp.sample(0)?.iter().map(|&v| 0.5 + 0.5 * v).collect();
            (p, a)
        }
        Place::At(x) => (vec![x], vec![1.0]),
    };
    let norm = a.iter().fold(0f32, |s, v| s + v * v).sqrt();
    a.iter_mut().for_each(|v| *v /= norm);
    tone_table(&p, w, &mut tone);
    Ok((a, tone))
}

/// `t`'s tones added to every plane's centred k-space: per-line and per-coil phases from the row
/// draws, summed RMS `ratio` times the sample's k-space RMS.
pub(crate) fn add_planned_tones(ctx: &Ctx, buf: &mut [C32], t: &Tones) -> Result<Applied> {
    let [b, c, h, w] = ctx.shape;
    let (j, per) = (t.j, t.per);
    let mut rows = vec![0f32; b * per];
    t.u.fill(0, &mut rows)?;
    let n = h * w;
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    // The RMS per sample; the tone sum per plane in parallel.
    let gains: Vec<f32> = sample_rms_floor(buf, c * n, None, ctx.threads)?
        .iter()
        .map(|rms| t.ratio as f32 * rms)
        .collect();
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, k, tmp| {
        let (s, coil) = (p / c, p % c);
        let r = &rows[s * per..(s + 1) * per];
        add_tones(k, (h, w, j), coil, r, &t.a, &t.tone, gains[s], &mut tmp.c);
        Ok(())
    })?;
    Ok(Applied::Computed)
}

/// `exp(-2πi p_j f_x)` for every tone position `p` (px) and centred frequency of `w`, `[J, W]`
/// appended to `out` (`readout_tone_field`'s `tones`).
pub fn tone_table(p: &[f32], w: usize, out: &mut Vec<C32>) {
    let (two_pi, kx) = (std::f64::consts::TAU as f32, centred_freqs(w));
    out.extend(p.iter().flat_map(|&pj| {
        let c0 = -two_pi * pj;
        kx.iter().map(move |&f| cis(c0 * f))
    }));
}

/// Plane `k` (`H x W`, coil `coil`) plus `g` times its tones: row `y` gains
/// `sum_j a_j exp(2πi (r[y J + j] + r[H J + coil J + j])) tone[j]`, `r` the sample's `H J + C J`
/// uniforms (line phases, then coil phases); `tmp` holds one row's weights.
#[allow(clippy::too_many_arguments)]
pub fn add_tones(
    k: &mut [C32],
    (h, w, j): (usize, usize, usize),
    coil: usize,
    r: &[f32],
    a: &[f32],
    tone: &[C32],
    g: f32,
    tmp: &mut Vec<C32>,
) {
    // One row of sums, tone by tone: the same order of additions as a per-sample fold, vectorised.
    tmp.clear();
    tmp.resize(w, C32::new(0.0, 0.0));
    for ky in 0..h {
        tmp.fill(C32::new(0.0, 0.0));
        for t in 0..j {
            let v = tone_weight(r, (h, j), coil, (ky, t), a);
            accumulate_tone(tmp, v, &tone[t * w..(t + 1) * w]);
        }
        let row = &mut k[ky * w..(ky + 1) * w];
        for (z, &f) in row.iter_mut().zip(tmp.iter()) {
            add_scaled(z, f, None, g);
        }
    }
}

/// Row `ky`'s weight of tone `t` on coil `coil`: `a_t exp(2πi (r[ky J + t] + r[H J + coil J + t]))`
/// (a device backend applies the same weights).
pub fn tone_weight(
    r: &[f32],
    (h, j): (usize, usize),
    coil: usize,
    (ky, t): (usize, usize),
    a: &[f32],
) -> C32 {
    let two_pi = std::f64::consts::TAU as f32;
    let ph = r[ky * j + t] * two_pi + r[h * j + coil * j + t] * two_pi;
    mul_real(cis(ph), a[t])
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub(crate) fn accumulate_tone(acc: &mut [C32], v: C32, tone: &[C32]) {
    for (s, &t) in acc.iter_mut().zip(tone) {
        *s += v * t;
    }
}
