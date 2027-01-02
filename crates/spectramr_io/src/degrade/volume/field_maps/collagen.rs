//! D22 `magic_angle` on a volume (`volume/magic_angle.py`): inside collagen patches `|x|` is scaled
//! by `exp(-TE / T2_eff) / exp(-TE / T2_base)`, `T2_eff = T2_base + (T2_max - T2_base) exp(-3 |3
//! cos^2 a - 1|)`, `a = pi/2 sin(wave)` one 3-D orientation wave per subject. The patches are
//! ellipsoids centred on voxels of the anatomy support (`|x|` of any coil above 5 % of the peak; the
//! whole FOV when empty; times `foreground_mask`), as many as cover `collagen_fraction` of it.
//!
//! Draws per sample: `randn`, the 3 normals of the wave's direction; `rand`, `2 + 4 512` uniforms:
//! the wave's frequency and phase, a centre per patch slot, then `(rz, ry, rx)` per slot. A centre
//! inverts the support's cumulative weight at its uniform. The owner draws centres with
//! `torch.multinomial` on the weights plus 1e-12, so a voxel outside the support can be one there
//! with that probability and never here.

use super::super::super::draws::Kind;
use super::super::super::grid::{half_extent, volume_axes};
use super::super::super::magic::MagicAngle;
use super::super::super::support::object_support;
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::{FieldPlan, wrap};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::core::scoped_par::for_each_run;
use crate::degrade::C32;
use crate::kernels::math::powpos::exp_f32;
use crate::kernels::math::sincos::sincos_f32;

pub(crate) const MAX_PATCHES: usize = 512;
/// The least radius and the radius span along `(z, y, x)`.
const RADII: [(f64, f64); 3] = [(0.02, 0.1), (0.02, 0.1), (0.03, 0.15)];

pub(crate) struct CollagenPlan {
    pub axes: [Vec<f32>; 3],
    /// Per sample: the wave's direction `(z, y, x)`, its `(f + 1) pi` and its phase.
    pub waves: Vec<[f32; 5]>,
    /// The centre uniforms, `[B, MAX_PATCHES]`.
    pub picks: Vec<f32>,
    /// The radii `(z, y, x)`, `[B, MAX_PATCHES]`.
    pub radii: Vec<[f32; 3]>,
    /// The patch count is `round(cover support_fraction box / patch)`.
    pub cover: f64,
    pub fov: f64,
    pub patch: f64,
    /// `-TE`, `T2_base`, `T2_max - T2_base`, `exp(-TE / T2_base)`.
    pub t2: [f32; 4],
    /// The `foreground_mask` volumes, one or one per sample.
    pub mask: Option<Vec<f32>>,
}

/// The `foreground_mask` input, `[B|1, 1, D, H, W]` or `[B|1, D, H, W]`.
fn foreground(v: &Vol) -> Result<Option<Vec<f32>>> {
    let Some(m) = v.ctx.inputs.get("foreground_mask") else {
        return Ok(None);
    };
    let [b, _, d, h, w] = v.shape;
    let fits = match m.shape[..] {
        [n, 1, dd, hh, ww] | [n, dd, hh, ww] => [dd, hh, ww] == [d, h, w] && (n == 1 || n == b),
        _ => false,
    };
    if !fits {
        return Err(Error::Value(format!(
            "magic_angle: foreground_mask must be [B|1, 1, D, H, W]; got {:?}",
            m.shape
        )));
    }
    Ok(Some(m.real()?.iter().map(|&f| f as f32).collect()))
}

impl VolRun for MagicAngle {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        // Any tissue class but "msk" has no ordered collagen: the owner returns `x`.
        let msk = match &self.tissue_class {
            None => true,
            Some(Meta::Str(t)) => t == "msk",
            Some(_) => false,
        };
        if v.theta <= 0.0 || !msk {
            return Ok(None);
        }
        let cover = self.collagen_fraction;
        if !(cover > 0.0 && cover <= 1.0) {
            return Err(Error::Value(format!(
                "magic_angle: collagen_fraction must be in (0, 1]; got {cover:?}"
            )));
        }
        let [b, _, d, h, w] = v.shape;
        let dims = [d, h, w];
        let scale = 1.0 + 2.0 * (cover - 0.05).max(0.0);
        let dir = v.ctx.draw("randn", Kind::Normal, b, 3)?;
        let u = v.ctx.draw("rand", Kind::Uniform, b, 2 + 4 * MAX_PATCHES)?;
        let (mut waves, mut picks, mut radii) = (Vec::new(), Vec::new(), Vec::new());
        for s in 0..b {
            let (n, r) = (dir.sample(s)?, u.sample(s)?);
            let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
            let freq = (3.0 * r[0] + 1.0) * std::f32::consts::PI;
            let phase = std::f64::consts::TAU as f32 * r[1];
            waves.push([n[0] / norm, n[1] / norm, n[2] / norm, freq, phase]);
            picks.extend_from_slice(&r[2..][..MAX_PATCHES]);
            radii.extend(r[2 + MAX_PATCHES..].as_chunks::<3>().0.iter().map(|q| {
                let at = |a: usize| (RADII[a].0 as f32 + RADII[a].1 as f32 * q[a]) * scale as f32;
                [at(0), at(1), at(2)]
            }));
        }
        let t2_max = self.t2_base + (self.t2_magic - self.t2_base) * v.theta;
        let mean: f64 = RADII.iter().map(|(a, s)| (a + 0.5 * s) * scale).product();
        wrap(FieldPlan::Collagen(CollagenPlan {
            axes: volume_axes(dims, v.geom.voxel_mm),
            waves,
            picks,
            radii,
            cover,
            fov: match v.geom.voxel_mm {
                None => 8.0,
                Some(vx) => {
                    let half = half_extent(dims, vx);
                    (0..3).map(|a| dims[a] as f64 * vx[a] / half).product()
                }
            },
            patch: 4.0 / 3.0 * std::f64::consts::PI * mean,
            t2: [
                -self.te as f32,
                self.t2_base as f32,
                (t2_max - self.t2_base) as f32,
                (-self.te / self.t2_base).exp() as f32,
            ],
            mask: foreground(v)?,
        }))
    }
}

/// The support weight of each row, summed in float64, as running totals.
fn row_totals(sup: &[f32], w: usize) -> Vec<f64> {
    let mut run = 0f64;
    sup.chunks(w)
        .map(|r| {
            run += r.iter().map(|&v| f64::from(v)).sum::<f64>();
            run
        })
        .collect()
}

/// The voxel where the running weight first passes `target`: the row, then the voxel in it.
fn pick(sup: &[f32], totals: &[f64], w: usize, target: f64) -> usize {
    let row = totals
        .partition_point(|&t| t <= target)
        .min(totals.len() - 1);
    let mut acc = if row > 0 { totals[row - 1] } else { 0.0 };
    let past = sup[row * w..][..w].iter().position(|&v| {
        acc += f64::from(v);
        acc > target
    });
    row * w + past.unwrap_or(w - 1)
}

impl CollagenPlan {
    /// The patches of sample `s` as `(centre, radius)` along `(z, y, x)`.
    fn patches(&self, s: usize, sup: &[f32], [_, h, w]: [usize; 3]) -> Vec<([f32; 3], [f32; 3])> {
        let totals = row_totals(sup, w);
        let total = totals.last().copied().unwrap_or(0.0);
        let share = (total as f32 / sup.len() as f32).max(1e-3);
        let n = (self.cover * f64::from(share) * self.fov / self.patch).round_ties_even();
        let n = n.clamp(1.0, MAX_PATCHES as f64) as usize;
        let slot = s * MAX_PATCHES;
        (slot..slot + n)
            .map(|q| {
                let i = pick(sup, &totals, w, f64::from(self.picks[q]) * total);
                let at = [i / (h * w), i / w % h, i % w];
                (std::array::from_fn(|a| self.axes[a][at[a]]), self.radii[q])
            })
            .collect()
    }

    /// The signal ratio at `(z, y, x)` for sample `s`'s wave.
    fn boost(&self, s: usize, [z, y, x]: [f32; 3]) -> f32 {
        let [uz, uy, ux, freq, phase] = self.waves[s];
        let arg = freq * (uz * z + uy * y + ux * x);
        let angle = std::f32::consts::FRAC_PI_2 * sincos_f32(arg + phase).0;
        let c = sincos_f32(angle).1;
        let dipolar = (3.0 * (c * c) - 1.0).abs();
        let [minus_te, base, span, norm] = self.t2;
        let t2 = base + span * exp_f32(-3.0 * dipolar);
        // torch divides a scalar by a tensor as `reciprocal(t2) scalar`.
        exp_f32((1.0 / t2) * minus_te) / norm
    }

    /// The `[B, D H W]` modulation of `x`.
    pub(super) fn factor(&self, v: &Vol, x: &[C32]) -> Result<Vec<f32>> {
        let [b, c, d, h, w] = v.shape;
        let (dims, plane, vol) = ([d, h, w], h * w, d * h * w);
        let mut sup = object_support(x, [b, c, d * h, w], 1e-8, v.threads)?;
        let mut out = vec![1f32; b * vol];
        let [az, ay, ax] = &self.axes;
        for (s, (sup, out)) in sup.chunks_mut(vol).zip(out.chunks_mut(vol)).enumerate() {
            if sup.iter().all(|&v| v == 0.0) {
                sup.fill(1.0);
            }
            if let Some(m) = &self.mask {
                let m = &m[if m.len() == vol { 0 } else { s * vol }..];
                sup.iter_mut().zip(m).for_each(|(v, f)| *v *= f);
            }
            let (sup, patches) = (&*sup, self.patches(s, sup, dims));
            let near = |q: f32, c: f32, r: f32| ((q - c) / r) * ((q - c) / r);
            for_each_run(out, plane, v.threads, |first, run| {
                for (n, out) in run.chunks_mut(plane).enumerate() {
                    let k = first + n;
                    let mut inside = vec![false; plane];
                    for (centre, radius) in &patches {
                        // Each square is below the sum, so a slice or row past one is outside.
                        let z2 = near(az[k], centre[0], radius[0]);
                        if z2 >= 1.0 {
                            continue;
                        }
                        for (row, &y) in inside.chunks_mut(w).zip(ay) {
                            let zy = z2 + near(y, centre[1], radius[1]);
                            if zy >= 1.0 {
                                continue;
                            }
                            for (hit, &x) in row.iter_mut().zip(ax) {
                                *hit |= zy + near(x, centre[2], radius[2]) < 1.0;
                            }
                        }
                    }
                    for (i, o) in out.iter_mut().enumerate() {
                        let weight = sup[k * plane + i];
                        if inside[i] && weight != 0.0 {
                            let at = [az[k], ay[i / w], ax[i % w]];
                            *o = 1.0 + (self.boost(s, at) - 1.0) * weight;
                        }
                    }
                }
            });
        }
        Ok(out)
    }
}
