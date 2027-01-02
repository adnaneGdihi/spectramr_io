//! D35 `metal_artifact` (`catalogue/metal_chemistry.py::metal_artifact_volume` through
//! `run_as_volume`, family iv), image space, on a one-slice stack (`b0_axis = 'slice'`): a sphere
//! of radius `a = θ max_radius_mm` at a seeded voxel of the central half plus a through-plane
//! offset `z0` in `[-a, a]` perturbs the field by the dipole `df = s (3 z² / r² - 1) / r³` (`r`
//! clamped to `a`, `s = γ̄ B0 Δχ a³ / 3`); the interior is voided, a gradient echo multiplies by
//! `|sinc(∂df/∂z thk TE)|`, and every source moves by `-df / BW_px` along readout and
//! `-thk df / BW_rf` (in slices) by bilinear splatting (`forward_map_readout`): what lands outside
//! the one slice or the FOV is dropped, and converging sources pile up.
//!
//! Draws: `rand`, 3 uniforms per sample (`per_sample_rand(B, 3)` on the call's generator: slice,
//! PE, RO centre) and `z0`, 1 per sample (on a second generator seeded `seed + 1`); natively the
//! stream with stride 4, `rand` at offset 0 and `z0` at 3. θ = 0 returns `x` after the checks.
//! Equivalence given the draws: every step in the owner's float32 order (`r³` as torch's `r r r`,
//! `r⁵` and `r⁷` libm `powf` against SLEEF, `sinc` as torch's scalar kernel); the splat adds in
//! `scatter_add_`'s order (corner by corner, sources in readout order), so out-of-FOV sources still
//! add `c 0` to the clamped edge pixel as the owner's do (a non-finite source turns it NaN).
//! The splat targets and weights are built once per sample and shared by its coils, and the op
//! reads `x` and writes `out` in one pass. Peak memory: nine `H W` tables per sample and two rows
//! per thread.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::elem::Elem;
use super::chemical::chemical_shift_pixels;
use super::draws::Kind;
use super::grid::mm_axis;
use super::inputs::voxel_mm;
use super::{Applied, C32, Ctx, Data, DataMut};

const AXIS: &str = "metal_artifact";

super::op::numbers!(CoreGather MetalArtifact = "metal_artifact" by metal_artifact {
    max_radius_mm = 5.0,
    delta_chi_ppm = 200.0,
    b0_T = 3.0,
    readout_bw_hz_per_px = 250.0,
    te_ms = 10.0,
    gradient_echo = 0.0,
    rf_bandwidth_hz = 1000.0,
});

/// A splat: the target's index in the accumulator and the weight.
pub(crate) type Tap = (u32, f32);

/// An image element as the two float accumulators it splats into (a real one's `im` is 0).
pub(crate) trait Parts: Elem {
    fn parts(self) -> (f32, f32);
    fn of(parts: (f32, f32)) -> Self;
}

impl Parts for f32 {
    fn parts(self) -> (f32, f32) {
        (self, 0.0)
    }
    fn of(p: (f32, f32)) -> f32 {
        p.0
    }
}

impl Parts for C32 {
    fn parts(self) -> (f32, f32) {
        (self.re, self.im)
    }
    fn of(p: (f32, f32)) -> C32 {
        C32::new(p.0, p.1)
    }
}

/// Per pixel of one sample: the kept fraction and, per splat corner (corner-major), the clamped
/// target column and the weight, from the readout and slice shifts.
struct Map {
    keep: Vec<f32>,
    taps: [Vec<Tap>; 4],
}

pub(crate) struct Params {
    pub a: f64,
    pub scale: f32,
    pub bw: f32,
    pub te: f32,
    pub rf: f32,
    pub gradient_echo: bool,
}

impl Params {
    /// The offset (Hz) and the kept fraction at `(z, y, x)` mm from the sphere, B0 along `rel[b0]`,
    /// for excited slices of `thk` mm.
    pub(crate) fn dipole(&self, rel: [f32; 3], b0: usize, thk: f32) -> (f32, f32) {
        let ([z, y, x], w, a2) = (rel, rel[b0], (self.a * self.a) as f32);
        let s2 = (z * z + y * y) + x * x;
        let r2 = s2.max(a2);
        let rr = r2.sqrt();
        let hz = (self.scale * ((3.0 * (w * w)) / r2 - 1.0)) / ((rr * rr) * rr);
        let mut keep = f32::from(u8::from(s2 >= a2));
        if self.gradient_echo {
            let r5 = rr.powf(5.0);
            let dw = if b0 == 0 { (6.0 * w) / r5 } else { 0.0 };
            let grad = self.scale * ((dw - ((15.0 * (w * w)) * z) / rr.powf(7.0)) + (3.0 * z) / r5);
            keep *= sinc(((grad * thk) * self.te) * 1e-3f32).abs();
        }
        (hz, keep)
    }

    /// The readout shift (px) and the slice shift (slices of pitch `pitch` mm) of an offset `hz`.
    pub(crate) fn shifts(&self, hz: f32, thk: f32, pitch: f32) -> (f32, f32) {
        (-(hz / self.bw), (((-thk) * hz) / self.rf) / pitch)
    }
}

fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        return 1.0;
    }
    let p = std::f32::consts::PI * x;
    p.sin() / p
}

/// The centre index `q + floor(u (n - 2q))`, at most `n - q - 1`, `q = n // 4`.
fn centre(u: f32, n: usize) -> f32 {
    let q = (n / 4) as f32;
    (q + (u * (n - 2 * (n / 4)) as f32).floor()).min((n - n / 4 - 1) as f32)
}

/// One sample's slice, row and column offsets (mm) from the sphere centre.
pub(crate) fn sample_axes(
    p: &Params,
    (r, z0): (&[f32], f32),
    n: [usize; 3],
    vox: [f64; 3],
) -> [Vec<f32>; 3] {
    let z0 = (2.0 * z0 - 1.0) * p.a as f32;
    std::array::from_fn(|a| {
        let (n, v) = (n[a], vox[a]);
        let off = (centre(r[a], n) - (n / 2) as f32) * v as f32;
        let off = if a == 0 { off + z0 } else { off };
        mm_axis(n, v).iter().map(|&q| q - off).collect()
    })
}

fn sample_map(p: &Params, axes: &[Vec<f32>; 3], thk: f32) -> Map {
    let [zs, ys, xs] = axes;
    let (h, w) = (ys.len(), xs.len());
    let mut m = Map {
        keep: Vec::with_capacity(h * w),
        taps: std::array::from_fn(|_| Vec::with_capacity(h * w)),
    };
    for &y in ys {
        for (j, &x) in xs.iter().enumerate() {
            let (hz, keep) = p.dipole([zs[0], y, x], 0, thk);
            m.keep.push(keep);
            let taps = corner_taps((0, j), (1, w), p.shifts(hz, thk, thk));
            m.taps.iter_mut().zip(taps).for_each(|(t, v)| t.push(v));
        }
    }
    m
}

/// The four splats of the source at slice `k` and column `j` of a `d x w` readout plane moved by
/// `shift` columns and `dz` slices, as the owner's four `scatter_add_`: the target is `slice w +
/// column`, and an out-of-stack or out-of-FOV corner weighs 0 at the clamped edge. The first two
/// (`dz = 0` keeps all their weight) are the owner's splat without a slice shift.
pub(crate) fn corner_taps(
    (k, j): (usize, usize),
    (d, w): (usize, usize),
    (shift, dz): (f32, f32),
) -> [Tap; 4] {
    let (top, deep) = ((w - 1) as f32, (d - 1) as f32);
    let (pos, zpos) = (j as f32 + shift, k as f32 + dz);
    let (xi, zi) = (pos.floor(), zpos.floor());
    let (xf, zf) = (pos - xi, zpos - zi);
    [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)].map(|(cz, cx)| {
        let wz = if cz == 0.0 { 1.0 - zf } else { zf };
        let wx = if cx == 0.0 { 1.0 - xf } else { xf };
        let (ix, iz) = (xi + cx, zi + cz);
        let ok = ix >= 0.0 && ix <= top && iz >= 0.0 && iz <= deep;
        let at = iz.clamp(0.0, deep) as usize * w + ix.clamp(0.0, top) as usize;
        (at as u32, if ok { wz * wx } else { 0.0 })
    })
}

/// The sources' parts added into the zeroed accumulators corner by corner, sources in order, as
/// the owner's `scatter_add_`.
pub(crate) fn splat<'a>(
    acc: &mut [(f32, f32)],
    src: &[(f32, f32)],
    taps: impl IntoIterator<Item = &'a [Tap]>,
) {
    acc.fill((0.0, 0.0));
    for t in taps {
        for (&(re, im), &(at, wt)) in src.iter().zip(t) {
            let a = &mut acc[at as usize];
            (a.0, a.1) = (a.0 + re * wt, a.1 + im * wt);
        }
    }
}

fn number(name: &str, v: f64) -> Result<f64> {
    if v.is_nan() || v <= 0.0 {
        return Err(Error::Value(format!("{AXIS}: {name} must be > 0; got {v}")));
    }
    Ok(v)
}

/// The checked options at θ (`None` at radius 0).
pub(crate) fn metal_params(o: &MetalArtifact, theta: f64) -> Result<Option<Params>> {
    let radius = number("max_radius_mm", o.max_radius_mm)?;
    let chi = o.delta_chi_ppm;
    let b0 = number("b0_T", o.b0_T)?;
    let bw = number("readout_bw_hz_per_px", o.readout_bw_hz_per_px)?;
    let te = number("te_ms", o.te_ms)?;
    let rf = number("rf_bandwidth_hz", o.rf_bandwidth_hz)?;
    if !chi.is_finite() || chi == 0.0 {
        return Err(Error::Value(format!(
            "{AXIS}: delta_chi_ppm must be finite and non-zero; got {chi}"
        )));
    }
    let a = theta * radius;
    Ok((a > 0.0).then(|| Params {
        a,
        scale: (chemical_shift_pixels(b0, 1.0, chi) * a.powf(3.0) / 3.0) as f32,
        bw: bw as f32,
        te: te as f32,
        rf: rf as f32,
        gradient_echo: o.gradient_echo != 0.0,
    }))
}

/// Each sample's (slice, PE, RO) uniforms and `z0` uniform.
pub(crate) fn metal_draws(ctx: &Ctx) -> Result<Vec<(Vec<f32>, f32)>> {
    let b = ctx.shape[0];
    let u = ctx.draw_at("rand", Kind::Uniform, b, 3, 4, 0)?;
    let u0 = ctx.draw_at("z0", Kind::Uniform, b, 1, 4, 3)?;
    (0..b)
        .map(|s| Ok((u.sample(s)?, u0.sample(s)?[0])))
        .collect()
}

/// A slice call past its checks (`None` at radius 0): the options, each sample's offsets and the
/// slice thickness.
pub(crate) type Setup = (Params, Vec<[Vec<f32>; 3]>, f32);

pub(crate) fn metal_setup(o: &MetalArtifact, ctx: &Ctx) -> Result<Option<Setup>> {
    let vox = voxel_mm(ctx, AXIS)?;
    let Some(p) = metal_params(o, ctx.theta)? else {
        return Ok(None);
    };
    let [_, _, h, w] = ctx.shape;
    let axes = metal_draws(ctx)?
        .iter()
        .map(|(r, z0)| sample_axes(&p, (r, *z0), [1, h, w], vox))
        .collect();
    Ok(Some((p, axes, vox[0] as f32)))
}

/// `x` splatted through its sample's map, row by row.
fn run<E: Parts>(maps: &[Map], ctx: &Ctx, x: &[E], out: &mut [E]) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    scoped_par::try_for_each_run(out, w, ctx.threads, |first, run| {
        let (mut src, mut acc) = (vec![(0f32, 0f32); w], vec![(0f32, 0f32); w]);
        for (r, row) in (first..).zip(run.chunks_exact_mut(w)) {
            let (m, o) = (&maps[r / (c * h)], (r % h) * w);
            for ((s, &v), &k) in src.iter_mut().zip(&x[r * w..]).zip(&m.keep[o..]) {
                *s = v.scale(k).parts();
            }
            splat(&mut acc, &src, m.taps.iter().map(|t| &t[o..o + w]));
            row.iter_mut().zip(&acc).for_each(|(v, &a)| *v = E::of(a));
        }
        Ok(())
    })
}

fn metal_artifact(o: &MetalArtifact, ctx: &Ctx, x: Data, out: DataMut) -> Result<Applied> {
    let Some((p, axes, thk)) = metal_setup(o, ctx)? else {
        return Ok(Applied::Identity);
    };
    let maps: Vec<Map> = axes.iter().map(|a| sample_map(&p, a, thk)).collect();
    match (x, out) {
        (Data::Real(x), DataMut::Real(out)) => run(&maps, ctx, x, out),
        (Data::Complex(x), DataMut::Complex(out)) => run(&maps, ctx, x, out),
        _ => unreachable!("dtypes checked by apply"),
    }?;
    Ok(Applied::Computed)
}
