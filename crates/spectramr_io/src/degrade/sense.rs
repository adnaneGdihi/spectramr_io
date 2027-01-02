//! Parallel-imaging axes (`catalogue/recon_sense.py`): D64 `gfactor_noise` here, D65
//! `pi_residual_aliasing` in `sense_pi.rs`, both on [`Setup`], the options, maps and covariance of
//! the owner's `sense_setup` on the call's [`Grid`]: a slice, or a volume (`volume/contrast`),
//! whose context is `[B, C, D H, W]`.
//!
//! D64 adds complex noise of std `f32(θ sigma_max) p99(|x|) g(r) sqrt(R / 2)` per real and
//! imaginary part to every channel, `p99` the sample's `_signal_level` over its channels and `g`
//! the SENSE g-factor ([`Sense::gfactor`]) of the `R = R_pe R_slice` aliased rows. θ <= 0 returns
//! `x` after `sigma_max` is checked. Maps are the `coil_maps` input `(1|B, C, [D,] H, W)` or, as the
//! owner, seeded smooth maps (draw `csm`, `per_sample_rand(B, C, 8)`); `coil_covariance` (real,
//! `C x C`) is inverted once. Noise draws `re`, `im` are `per_sample_normal_pair`'s layout.
//!
//! Draws: native draws come from the call's stream, `csm` and `eps` in disjoint uniform ranges of
//! each sample; equal in distribution only. Equivalence given the owner's draws: the maps within
//! float32 libm (`exp`, `sin`, `cos`), `g` and the residual within the float32 solve of the owner
//! against this float64 one, `condition(A_l) 1e-7` (see `native/tests/test_degrade_sense.py` for
//! the measured bound). Peak memory: the maps and one `(H/R) W R` buffer per call.

use std::borrow::Cow;

use super::super::coils::alias::AliasPlan;
use super::super::coils::maps_seeded::seeded_smooth_csm_3d;
use super::super::coils::sense::Sense;
use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::alloc;
use super::super::kernels::linalg::C64;
use super::super::kernels::math::elementwise::{
    CHUNK, magnitude_threads, map_chunks, try_for_chunks,
};
use super::draws::{Kind, segments};
use super::grid::field_axes_3d;
use super::inputs::voxel_mm_or_none;
use super::noise::{add_scaled, normal_pair, signal_levels};
use super::{Applied, C32, Ctx};

mod checks;
use checks::{acceleration, caipi, maps, psi_inverse};

super::op::opts!(Complex GfactorNoise = "gfactor_noise" by gfactor_noise {
    acceleration: Option<Meta> = opt_raw(),
    n_coils: Option<usize> = opt_count(),
    caipi_shift: Option<Meta> = opt_raw(),
    sigma_max: (f64, String) = opt_shown(0.1),
});

/// `R_pe` of a call's `acceleration`, for sizing a device workspace before the checks run.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn rate(given: &Option<Meta>, name: &str) -> Result<usize> {
    acceleration(given, name).map(|r| r.0)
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

/// The voxel grid of one call.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub dims: [usize; 3],
    pub voxel: Option<[f64; 3]>,
    /// A 2-D slice has no slice or kz axis to accelerate.
    pub slice: bool,
}

impl Grid {
    /// The one-slice grid of a 2-D call, its `voxel_mm` input checked.
    pub fn of_slice(ctx: &Ctx, name: &str) -> Result<Self> {
        Ok(Self {
            dims: [1, ctx.shape[2], ctx.shape[3]],
            voxel: voxel_mm_or_none(ctx, name)?,
            slice: true,
        })
    }
}

/// The owner's `sense_setup` for one call: validated acceleration, the maps (given or drawn) and
/// `Psi^-1`.
pub(crate) struct Setup {
    pub plan: AliasPlan,
    pub coils: usize,
    pub psi_inv: Option<Vec<f64>>,
    given: Option<(Vec<C64>, usize)>,
    /// The `csm` uniforms, `8 coils` a sample.
    drawn: Vec<f32>,
    axes: [Vec<f32>; 3],
}

impl Setup {
    /// `stride` and `offset` place the `csm` draw in each sample's uniform range; `pi` is the
    /// call's `(acceleration, caipi_shift)` as given.
    pub fn new(
        ctx: &Ctx,
        name: &str,
        grid: &Grid,
        coils: usize,
        (stride, offset): (usize, usize),
        pi: (&Option<Meta>, &Option<Meta>),
    ) -> Result<Self> {
        let ([b, ..], [d, h, w]) = (ctx.shape, grid.dims);
        let (r_pe, r_sl) = acceleration(pi.0, name)?;
        if grid.slice && r_sl != 1 {
            return Err(Error::Value(format!(
                "{name}: a 2-D slice has no slice/kz acceleration; got R_slice = {r_sl}"
            )));
        }
        if coils < r_pe.saturating_mul(r_sl) {
            return Err(Error::Value(format!(
                "{name}: SENSE at R = {r_pe}x{r_sl} needs at least {} coils; got {coils}",
                r_pe.saturating_mul(r_sl)
            )));
        }
        let plan = AliasPlan::caipi([d, h], [r_sl, r_pe], caipi(pi.1, (r_pe, r_sl), name)?)?;
        let per = csm_len(name, coils, (d * h, w))?;
        alloc::reserve(
            alloc::elems(&[coils, d, h, w], name, "n_coils")?,
            16,
            name,
            "n_coils",
        )?;
        alloc::reserve(
            alloc::elems(&[b, per], name, "n_coils")?,
            4,
            name,
            "n_coils",
        )?;
        let (given, drawn) = match ctx.inputs.get("coil_maps") {
            Some(m) => (Some(maps(m, name, (b, coils, grid.dims))?), Vec::new()),
            None => {
                let u = ctx.draw_at("csm", Kind::Uniform, b, per, stride, offset)?;
                (None, u.all(b)?)
            }
        };
        let psi_inv = match ctx.inputs.get("coil_covariance") {
            None => None,
            Some(a) => Some(psi_inverse(a.real()?, &a.shape, coils, name)?),
        };
        Ok(Self {
            plan,
            coils,
            psi_inv,
            given,
            drawn,
            axes: field_axes_3d(grid.dims, grid.voxel).0,
        })
    }

    /// The `coil_maps` input and its batch (1 or B), when given (the device stage's check).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn given(&self) -> Option<(&[C64], usize)> {
        self.given.as_ref().map(|(v, b)| (v.as_slice(), *b))
    }

    /// The `csm` uniforms and the map coordinate axes `[zs, ys, xs]` of seeded maps.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn drawn(&self) -> (&[f32], &[Vec<f32>; 3]) {
        (&self.drawn, &self.axes)
    }

    pub fn sense(&self, w: usize) -> Sense<'_> {
        Sense {
            plan: self.plan,
            coils: self.coils,
            w,
            psi_inv: self.psi_inv.as_deref(),
        }
    }

    /// Sample `s`'s maps `(C, [D,] H, W)`.
    pub fn csm(&self, ctx: &Ctx, s: usize) -> Result<Cow<'_, [C64]>> {
        if let Some((v, batch)) = &self.given {
            let len = self.coils * ctx.shape[2] * ctx.shape[3];
            let at = (if *batch == 1 { 0 } else { s }) * len;
            return Ok(Cow::Borrowed(&v[at..at + len]));
        }
        let u = &self.drawn[8 * self.coils * s..][..8 * self.coils];
        let axes = self.axes.each_ref().map(Vec::as_slice);
        let maps = seeded_smooth_csm_3d(u, axes, ctx.threads)?;
        let mut wide = vec![C64::new(0.0, 0.0); maps.len()];
        map_chunks(&maps, &mut wide, ctx.threads, |a, d| {
            d.iter_mut()
                .zip(a)
                .for_each(|(d, z)| *d = C64::new(f64::from(z.re), f64::from(z.im)));
        })?;
        Ok(Cow::Owned(wide))
    }
}

/// Marks the owner's draws read when a θ <= 0 call returns `x` without drawing.
pub(crate) fn leave_draws(ctx: &Ctx, names: &[&str]) {
    names.iter().for_each(|n| {
        ctx.draws.take(n);
    });
}

/// D64's checks, maps and covariance, and `f32(θ sigma_max)`; `None` when θ <= 0 returns `x`.
pub(crate) fn gfactor_setup(
    o: &GfactorNoise,
    ctx: &Ctx,
    grid: &Grid,
) -> Result<Option<(Setup, f32)>> {
    const NAME: &str = "gfactor_noise";
    let sigma_max = o.sigma_max.0;
    if sigma_max < 0.0 {
        return Err(Error::Value(format!(
            "{NAME}: sigma_max must be >= 0; got {}",
            o.sigma_max.1
        )));
    }
    if ctx.theta <= 0.0 {
        leave_draws(ctx, &["csm", "re", "im"]);
        return Ok(None);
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
    let [_, _, h, w] = ctx.shape;
    let pi = (&o.acceleration, &o.caipi_shift);
    let per = csm_len(NAME, coils, (h, w))?;
    let setup = Setup::new(ctx, NAME, grid, coils, (per, 0), pi)?;
    Ok(Some((setup, (ctx.theta * sigma_max) as f32)))
}

fn gfactor_noise(o: &GfactorNoise, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let grid = Grid::of_slice(ctx, "gfactor_noise")?;
    match gfactor_setup(o, ctx, &grid)? {
        Some((setup, scale)) => add_gfactor_noise(&setup, scale, ctx, buf),
        None => Ok(Applied::Identity),
    }
}

/// D64 past its checks, in place.
pub(super) fn add_gfactor_noise(
    setup: &Setup,
    scale: f32,
    ctx: &Ctx,
    buf: &mut [C32],
) -> Result<Applied> {
    let [b, _, h, w] = ctx.shape;
    let (hw, n) = (h * w, ctx.per_sample());
    let sense = setup.sense(w);
    // Maps given once for the batch have one g-map.
    let solved = setup.given().map_or(b, |(_, batch)| batch);
    let mut g = Vec::with_capacity(solved * hw);
    for s in 0..solved {
        g.extend(sense.gfactor(&setup.csm(ctx, s)?, ctx.threads)?);
    }
    let mut mag = vec![0f32; buf.len()];
    magnitude_threads(buf, &mut mag, ctx.threads)?;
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
                let m = (sigma[s] * g[(s % solved) * hw + p]) * root;
                add_scaled(&mut piece[k], C32::new(r[k], i[k]), None, m);
                p = if p + 1 == hw { 0 } else { p + 1 };
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}
