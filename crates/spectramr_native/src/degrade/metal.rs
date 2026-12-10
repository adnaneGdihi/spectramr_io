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
//! Peak memory: three `H W` tables per sample and one row per thread.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::elementwise::mul_real;
use super::chemical::chemical_shift_pixels;
use super::draws::Kind;
use super::grid::mm_axis;
use super::inputs::voxel_mm;
use super::{C32, Ctx, DataMut};

const AXIS: &str = "metal_artifact";

super::op::numbers!(Core MetalArtifact = "metal_artifact" by metal_artifact {
    max_radius_mm = 5.0,
    delta_chi_ppm = 200.0,
    b0_T = 3.0,
    readout_bw_hz_per_px = 250.0,
    te_ms = 10.0,
    gradient_echo = 0.0,
    rf_bandwidth_hz = 1000.0,
});

/// Per pixel of one sample: the kept fraction, the readout shift and the slice shift.
struct Map {
    keep: Vec<f32>,
    shift: Vec<f32>,
    dz: Vec<f32>,
}

struct Params {
    a: f64,
    scale: f32,
    bw: f32,
    te: f32,
    rf: f32,
    gradient_echo: bool,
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

fn sample_map(p: &Params, r: &[f32], z0: f32, h: usize, w: usize, vox: [f64; 3]) -> Map {
    let a32 = p.a as f32;
    let z0 = (2.0 * z0 - 1.0) * a32;
    let rel = |n: usize, v: f64, c: f32| -> Vec<f32> {
        let off = (c - (n / 2) as f32) * v as f32;
        mm_axis(n, v).iter().map(|&q| q - off).collect()
    };
    let z = 0.0f32 - ((centre(r[0], 1) - 0.0) * vox[0] as f32 + z0);
    let (ys, xs) = (
        rel(h, vox[1], centre(r[1], h)),
        rel(w, vox[2], centre(r[2], w)),
    );
    let a2 = (p.a * p.a) as f32;
    let (thk, v0) = (vox[0] as f32, vox[0] as f32);
    let mut m = Map {
        keep: Vec::with_capacity(h * w),
        shift: Vec::with_capacity(h * w),
        dz: Vec::with_capacity(h * w),
    };
    for &y in &ys {
        for &x in &xs {
            let s2 = (z * z + y * y) + x * x;
            let r2 = s2.max(a2);
            let rr = r2.sqrt();
            let hz = (p.scale * ((3.0 * (z * z)) / r2 - 1.0)) / ((rr * rr) * rr);
            let mut keep = f32::from(u8::from(s2 >= a2));
            if p.gradient_echo {
                let r5 = rr.powf(5.0);
                let dw = (6.0 * z) / r5;
                let grad =
                    p.scale * ((dw - ((15.0 * (z * z)) * z) / rr.powf(7.0)) + (3.0 * z) / r5);
                keep *= sinc(((grad * thk) * p.te) * 1e-3f32).abs();
            }
            m.keep.push(keep);
            m.shift.push(-(hz / p.bw));
            m.dz.push((((-thk) * hz) / p.rf) / v0);
        }
    }
    m
}

/// One row's sources `src` splatted into `row` (zeroed first), as the owner's four `scatter_add_`.
fn splat(row: &mut [f32], src: &[f32], shift: &[f32], dz: &[f32]) {
    let w = row.len();
    let top = (w - 1) as f32;
    row.fill(0.0);
    for (cz, cx) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
        for j in 0..w {
            let pos = j as f32 + shift[j];
            let zpos = 0.0 + dz[j];
            let (xi, zi) = (pos.floor(), zpos.floor());
            let (xf, zf) = (pos - xi, zpos - zi);
            let wz = if cz == 0.0 { 1.0 - zf } else { zf };
            let wx = if cx == 0.0 { 1.0 - xf } else { xf };
            let (ix, iz) = (xi + cx, zi + cz);
            let ok = ix >= 0.0 && ix <= top && iz >= 0.0 && iz <= 0.0;
            let wt = if ok { wz * wx } else { 0.0 };
            row[ix.clamp(0.0, top) as usize] += src[j] * wt;
        }
    }
}

fn number(name: &str, v: f64) -> Result<f64> {
    if v.is_nan() || v <= 0.0 {
        return Err(Error::Value(format!("{AXIS}: {name} must be > 0; got {v}")));
    }
    Ok(v)
}

fn metal_artifact(o: &MetalArtifact, ctx: &Ctx, out: DataMut) -> Result<()> {
    let vox = voxel_mm(ctx, AXIS)?;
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
    let gradient_echo = o.gradient_echo != 0.0;
    let a = ctx.theta * radius;
    if a <= 0.0 {
        return Ok(());
    }
    let [b, c, h, w] = ctx.shape;
    let u = ctx.draw_at("rand", Kind::Uniform, b, 3, 4, 0)?;
    let u0 = ctx.draw_at("z0", Kind::Uniform, b, 1, 4, 3)?;
    let p = Params {
        a,
        scale: (chemical_shift_pixels(b0, 1.0, chi) * a.powf(3.0) / 3.0) as f32,
        bw: bw as f32,
        te: te as f32,
        rf: rf as f32,
        gradient_echo,
    };
    let maps = (0..b)
        .map(|s| Ok(sample_map(&p, &u.sample(s)?, u0.sample(s)?[0], h, w, vox)))
        .collect::<Result<Vec<Map>>>()?;
    let maps = &maps;
    let at = move |r: usize| (&maps[r / (c * h)], (r % h) * w);
    match out {
        DataMut::Real(x) => scoped_par::try_for_each_run(x, w, ctx.threads, |first, run| {
            let mut src = vec![0f32; w];
            for (k, row) in run.chunks_exact_mut(w).enumerate() {
                let (m, o) = at(first + k);
                for (s, (&v, &kp)) in src.iter_mut().zip(row.iter().zip(&m.keep[o..])) {
                    *s = v * kp;
                }
                splat(row, &src, &m.shift[o..o + w], &m.dz[o..o + w]);
            }
            Ok::<(), Error>(())
        }),
        DataMut::Complex(z) => scoped_par::try_for_each_run(z, w, ctx.threads, |first, run| {
            let (mut re, mut im, mut acc) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
            for (k, row) in run.chunks_exact_mut(w).enumerate() {
                let (m, o) = at(first + k);
                for (j, v) in row.iter().enumerate() {
                    let y: C32 = mul_real(*v, m.keep[o + j]);
                    (re[j], im[j]) = (y.re, y.im);
                }
                let (sh, dz) = (&m.shift[o..o + w], &m.dz[o..o + w]);
                splat(&mut acc, &re, sh, dz);
                row.iter_mut().zip(&acc).for_each(|(v, &a)| v.re = a);
                splat(&mut acc, &im, sh, dz);
                row.iter_mut().zip(&acc).for_each(|(v, &a)| v.im = a);
            }
            Ok::<(), Error>(())
        }),
    }?;
    Ok(())
}
