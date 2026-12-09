//! Parallel-imaging axes on 2-D slices (`catalogue/recon_sense.py`, `SLICE_2D`): D64 `gfactor_noise`
//! here, D65 `pi_residual_aliasing` in `sense_pi.rs`, both on [`Setup`], the options, maps and
//! covariance of the owner's `sense_setup`.
//!
//! D64 adds complex noise of std `f32(θ sigma_max) p99(|x|) g(r) sqrt(R / 2)` per real and
//! imaginary part to every channel, `p99` the sample's `_signal_level` over its channels and `g`
//! the SENSE g-factor ([`Sense::gfactor`]) of the `R = acceleration[0]` aliased rows. θ <= 0 returns
//! `x` after `sigma_max` is checked. Maps are the `coil_maps` input `(1|B, C, [1,] H, W)` or, as the
//! owner, seeded smooth maps (draw `csm`, `per_sample_rand(B, C, 8)`); `coil_covariance` (real,
//! `C x C`) is inverted once. Noise draws `re`, `im` are `per_sample_normal_pair`'s layout.
//!
//! Draws: native draws come from the call's stream, `csm` and `eps` in disjoint uniform ranges of
//! each sample; equal in distribution only. Equivalence given the owner's draws: the maps within
//! float32 libm (`exp`, `sin`, `cos`), `g` and the residual within the float32 solve of the owner
//! against this float64 one, `condition(A_l) 1e-7` (see `native/tests/test_degrade_sense.py` for
//! the measured bound). Peak memory: the maps and one `(H/R) W R` buffer per call.

use super::super::coils::alias::AliasPlan;
use super::super::coils::maps_seeded::seeded_smooth_csm;
use super::super::coils::sense::Sense;
use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::linalg::C64;
use super::super::kernels::linalg::inv::invert;
use super::super::kernels::math::elementwise::{CHUNK, magnitude_threads, try_for_chunks};
use super::draws::{Kind, Src, segments};
use super::grid::field_axes;
use super::inputs::Input;
use super::inputs::voxel_mm_or_none;
use super::noise::{add_scaled, normal_pair, signal_levels};
use super::op_read::{debug, retired_repr};
use super::{Applied, C32, Ctx};

super::op::opts!(Complex GfactorNoise = "gfactor_noise" by gfactor_noise {
    acceleration: Option<Meta> = opt_raw(),
    n_coils: Option<usize> = opt_count(),
    caipi_shift: Option<Meta> = opt_raw(),
    sigma_max: (f64, String) = opt_shown(0.1),
});

fn tuple(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn whole(r: &Meta, what: &str) -> Result<usize> {
    let v = match r {
        Meta::Float(v) => *v,
        Meta::Int(v) => *v as f64,
        Meta::Bool(b) => f64::from(u8::from(*b)),
        other => {
            return Err(Error::Type(format!(
                "{what} must be a number, got {}",
                debug(other)
            )));
        }
    };
    if v.fract() != 0.0 || !(1.0..=1e9).contains(&v) {
        return Err(Error::Value(format!(
            "{what} must be a whole number >= 1 to alias the FOV; got {}",
            retired_repr(r)
        )));
    }
    Ok(v as usize)
}

/// `(R_pe, R_slice)`: `acceleration`, default `(2, 1)`.
fn acceleration(given: &Option<Meta>, name: &str) -> Result<(usize, usize)> {
    let what = format!("{name}: acceleration");
    let pair = match given {
        None => return Ok((2, 1)),
        Some(Meta::List(v) | Meta::Tuple(v)) if v.len() == 2 => v,
        Some(o @ (Meta::List(_) | Meta::Tuple(_))) => {
            return Err(Error::Value(format!(
                "{what} must hold (R_pe, R_slice); got {}",
                retired_repr(o)
            )));
        }
        Some(o) => {
            return Err(Error::Type(format!(
                "{what} must be a (R_pe, R_slice) pair, got {}",
                debug(o)
            )));
        }
    };
    Ok((whole(&pair[0], &what)?, whole(&pair[1], &what)?))
}

/// The `csm` draw per sample, `coils * 8`, refused by name when that draw or the `(C, H, W)` maps
/// cannot be sized: `n_coils` is the caller's, unbounded.
pub(super) fn csm_len(name: &str, coils: usize, (h, w): (usize, usize)) -> Result<usize> {
    let fits = |n: Option<usize>, size: usize| n.filter(|&n| n <= isize::MAX as usize / size);
    let maps = coils.checked_mul(h).and_then(|n| n.checked_mul(w));
    match (fits(coils.checked_mul(8), 4), fits(maps, size_of::<C64>())) {
        (Some(per), Some(_)) => Ok(per),
        _ => Err(Error::Value(format!(
            "{name}: n_coils = {coils} is too large to size the coil maps and draws"
        ))),
    }
}

/// The owner's `sense_setup` for one call: validated acceleration, the maps (given or drawn) and
/// `Psi^-1`.
pub(super) struct Setup<'a> {
    pub plan: AliasPlan,
    pub coils: usize,
    pub psi_inv: Option<Vec<f64>>,
    given: Option<(Vec<C64>, usize)>,
    drawn: Option<Src<'a>>,
    axes: (Vec<f32>, Vec<f32>),
}

impl<'a> Setup<'a> {
    /// `stride` and `offset` place the `csm` draw in each sample's uniform range; `pi` is the
    /// call's `(acceleration, caipi_shift)` as given.
    pub fn new(
        ctx: &Ctx<'a>,
        name: &str,
        coils: usize,
        (stride, offset): (usize, usize),
        pi: (&Option<Meta>, &Option<Meta>),
    ) -> Result<Self> {
        let [b, _, h, w] = ctx.shape;
        let (r_pe, r_sl) = acceleration(pi.0, name)?;
        if r_sl != 1 {
            return Err(Error::Value(format!(
                "{name}: a 2-D slice has no slice/kz acceleration; got R_slice = {r_sl}"
            )));
        }
        if coils < r_pe * r_sl {
            return Err(Error::Value(format!(
                "{name}: SENSE at R = {r_pe}x{r_sl} needs at least {} coils; got {coils}",
                r_pe * r_sl
            )));
        }
        match pi.1 {
            None | Some(Meta::None | Meta::Bool(_)) => {}
            Some(Meta::Int(v)) if *v >= 0 => {}
            Some(o) => {
                return Err(Error::Value(format!(
                    "{name}: caipi_shift must be an integer >= 0; got {}",
                    retired_repr(o)
                )));
            }
        }
        let per = csm_len(name, coils, (h, w))?;
        let voxel = voxel_mm_or_none(ctx, name)?;
        let (given, drawn) = match ctx.inputs.get("coil_maps") {
            Some(m) => (Some(maps(m, name, (b, coils, h, w))?), None),
            None => (
                None,
                Some(ctx.draw_at("csm", Kind::Uniform, b, per, stride, offset)?),
            ),
        };
        let psi_inv = match ctx.inputs.get("coil_covariance") {
            None => None,
            Some(a) => Some(psi_inverse(a.real()?, &a.shape, coils, name)?),
        };
        Ok(Self {
            plan: AliasPlan::new(h, r_pe)?,
            coils,
            psi_inv,
            given,
            drawn,
            axes: field_axes(h, w, voxel),
        })
    }

    pub fn sense(&self, w: usize) -> Sense<'_> {
        Sense {
            plan: self.plan,
            coils: self.coils,
            w,
            psi_inv: self.psi_inv.as_deref(),
        }
    }

    /// Sample `s`'s maps `(C, H, W)`.
    pub fn csm(&self, ctx: &Ctx, s: usize) -> Result<Vec<C64>> {
        let [_, _, h, w] = ctx.shape;
        if let Some((v, batch)) = &self.given {
            let len = self.coils * h * w;
            let at = (if *batch == 1 { 0 } else { s }) * len;
            return Ok(v[at..at + len].to_vec());
        }
        let u = self
            .drawn
            .as_ref()
            .ok_or_else(|| Error::Value("no coil-map draw".into()))?;
        let maps = seeded_smooth_csm(&u.sample(s)?, &self.axes.0, &self.axes.1, ctx.threads)?;
        Ok(maps
            .iter()
            .map(|z| C64::new(f64::from(z.re), f64::from(z.im)))
            .collect())
    }
}

/// `(1|B, C, [1,] H, W)` complex maps, flattened, and their batch.
fn maps(
    m: &Input,
    name: &str,
    (b, c, h, w): (usize, usize, usize, usize),
) -> Result<(Vec<C64>, usize)> {
    let five = match m.shape.as_slice() {
        [b0, c0, h0, w0] => [*b0, *c0, 1, *h0, *w0],
        [b0, c0, d0, h0, w0] => [*b0, *c0, *d0, *h0, *w0],
        _ => [usize::MAX; 5],
    };
    if (five[0] != 1 && five[0] != b) || five[1..] != [c, 1, h, w] {
        return Err(Error::Value(format!(
            "{name}: coil_maps must be (1|B, {c}, [1,] {h}, {w}); got {}",
            tuple(&five)
        )));
    }
    Ok((m.complex(), five[0]))
}

fn psi_inverse(v: &[f64], shape: &[usize], n: usize, name: &str) -> Result<Vec<f64>> {
    if shape != [n, n] {
        return Err(Error::Value(format!(
            "{name}: coil_covariance must be {n} x {n}; got {}",
            tuple(shape)
        )));
    }
    let a: Vec<C64> = v.iter().map(|&x| C64::new(x, 0.0)).collect();
    let mut inv = vec![C64::new(0.0, 0.0); n * n];
    invert(&a, n, &mut inv)?;
    Ok(inv.iter().map(|z| z.re).collect())
}

/// Marks the owner's draws read when a θ <= 0 call returns `x` without drawing.
pub(super) fn leave_draws(ctx: &Ctx, names: &[&str]) {
    names.iter().for_each(|n| {
        ctx.draws.take(n);
    });
}

fn gfactor_noise(o: &GfactorNoise, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    const NAME: &str = "gfactor_noise";
    voxel_mm_or_none(ctx, NAME)?;
    let sigma_max = o.sigma_max.0;
    if sigma_max < 0.0 {
        return Err(Error::Value(format!(
            "{NAME}: sigma_max must be >= 0; got {}",
            o.sigma_max.1
        )));
    }
    if ctx.theta <= 0.0 {
        leave_draws(ctx, &["csm", "re", "im"]);
        return Ok(Applied::Identity);
    }
    let coils = match ctx.inputs.get("coil_maps") {
        None => o.n_coils.unwrap_or(8),
        Some(m) => {
            let c = *m.shape.get(1).unwrap_or(&0);
            match o.n_coils {
                Some(n) if n != c => {
                    return Err(Error::Value(format!(
                        "{NAME}: n_coils = {n} (kwarg or scanner profile) disagrees with the {c} coils of coil_maps"
                    )));
                }
                _ => c,
            }
        }
    };
    let [b, _, h, w] = ctx.shape;
    let (hw, n) = (h * w, ctx.per_sample());
    let pi = (&o.acceleration, &o.caipi_shift);
    let setup = Setup::new(ctx, NAME, coils, (csm_len(NAME, coils, (h, w))?, 0), pi)?;
    let sense = setup.sense(w);
    let mut g = Vec::with_capacity(b * hw);
    for s in 0..b {
        g.extend(sense.gfactor(&setup.csm(ctx, s)?, ctx.threads)?);
    }
    let mut mag = vec![0f32; buf.len()];
    magnitude_threads(buf, &mut mag, ctx.threads)?;
    let scale = (ctx.theta * sigma_max) as f32;
    let sigma: Vec<f32> = signal_levels(ctx, &mag)?
        .iter()
        .map(|&l| scale * l)
        .collect();
    let root = (setup.plan.size() as f64 / 2.0).sqrt() as f32;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    try_for_chunks(buf, ctx.threads, |start, piece| {
        let (mut r, mut i) = ([0f32; CHUNK], [0f32; CHUNK]);
        re.fill(start, &mut r[..piece.len()])?;
        im.fill(start, &mut i[..piece.len()])?;
        for (s, at, len) in segments(start, piece.len(), n) {
            let mut p = (start + at) % n % hw;
            for k in at..at + len {
                let m = (sigma[s] * g[s * hw + p]) * root;
                add_scaled(&mut piece[k], C32::new(r[k], i[k]), None, m);
                p = if p + 1 == hw { 0 } else { p + 1 };
            }
        }
        Ok(())
    })?;
    Ok(Applied::Done)
}
