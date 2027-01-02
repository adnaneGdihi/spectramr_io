//! Real gains per voxel, the input keeping its dtype and sign:
//!
//! - `chemical_shift_phase` (`chemical_shift_phase_volume`): `|(1 - f) + f e^{iφ}|`, `f` the 3-D
//!   seeded smooth field (`rand`, 16 uniforms per sample) rescaled to `[0, fat_fraction]`, or a
//!   `fat_map` input `(B or 1, 1, D, H, W)`, read at θ > 0 only. Equivalence: the 2-D gain.
//! - `flow_voids`: `1 - V (1 - f)`, `V` the seeded discs (cylinders along D) or a rank-5
//!   `vessel_map`, `f` the spin-echo washout over the excited thickness: the slab `D voxel` in 3-D,
//!   the slice in a multislice stack. Bitwise given the draws.
//!
//! Peak memory: `chemical_shift_phase` a field and a gain volume per
//! sample, `flow_voids` one row per thread.

use super::super::super::super::core::error::{Error, Result};
use super::super::super::draws::Kind;
use super::super::super::fat_water::{
    ChemicalShiftPhase, check_fractions, check_options, fat_fraction, fat_gain, fat_phase,
};
use super::super::super::flow::{FlowVoids, positive, washed_out};
use super::super::super::kspace::table;
use super::super::super::metal::Parts;
use super::super::fields::{smooth_draws, smooth_from};
use super::super::geometry::Mode;
use super::super::inflow::{N_DRAWS, vessels};
use super::super::plan::{Vessels, VolPlan};
use super::super::{Vol, VolRun};
use super::{ChemPlan, scale_rows, wrap};

const FAT: &str = "chemical_shift_phase";
const VOIDS: &str = "flow_voids";
/// The owner's slice thickness without a geometry to take it from.
const DEFAULT_THICKNESS_MM: f64 = 5.0;

pub(crate) struct FatPlan {
    pub field: FatField,
    /// `(cos φ, sin φ)` of fat against water.
    pub phase: (f32, f32),
}

pub(crate) enum FatField {
    /// The map, `[B or 1, D, H, W]`.
    Map(Vec<f32>),
    /// The seeded field of `modes` (16 uniforms a sample), rescaled to `[0, ff]`.
    Seeded { ff: f32, modes: Vec<f32> },
}

pub(crate) struct VoidPlan {
    pub vessels: Vessels,
    /// `1 - f`, the signal a vessel voxel loses.
    pub lost: f32,
}

/// The `fat_map` input's values, checked as the owner.
fn fat_map(v: &Vol) -> Result<Option<Vec<f32>>> {
    let Some(m) = v.ctx.inputs.get("fat_map") else {
        return Ok(None);
    };
    let [b, _, d, h, w] = v.shape;
    let s = &m.shape;
    if s.len() != 5 || s[1] != 1 || (s[0] != 1 && s[0] != b) {
        return Err(Error::Value(format!(
            "{FAT}: fat_map must be (B or 1, 1, D, H, W); got {s:?}"
        )));
    }
    if s[2..] != [d, h, w] {
        return Err(Error::Value(format!(
            "{FAT}: fat_map {:?} != {:?}",
            &s[2..],
            [d, h, w]
        )));
    }
    let f: Vec<f32> = m.real()?.iter().map(|&v| v as f32).collect();
    check_fractions(&f)?;
    Ok(Some(f))
}

impl VolRun for ChemicalShiftPhase {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        check_options(self)?;
        if v.theta <= 0.0 {
            return wrap(ChemPlan::Input);
        }
        let field = match fat_map(v)? {
            Some(m) => FatField::Map(m),
            None => FatField::Seeded {
                ff: self.fat_fraction as f32,
                modes: smooth_draws(v.ctx, v.shape[0])?,
            },
        };
        let phase = fat_phase(self, v.theta);
        wrap(ChemPlan::Fat(FatPlan { field, phase }))
    }
}

pub(super) fn fat<E: Parts>(p: &FatPlan, v: &Vol, x: &[E], out: &mut [E]) -> Result<()> {
    let [b, _, d, h, w] = v.shape;
    let vol = d * h * w;
    let gain = match &p.field {
        FatField::Map(m) => table(m.len() / w, w, v.threads, |r, row: &mut [f32]| {
            for (g, &f) in row.iter_mut().zip(&m[r * w..]) {
                *g = fat_gain(f, p.phase);
            }
        }),
        FatField::Seeded { ff, modes } => {
            let field = smooth_from(modes, [b, d, h, w]);
            let to_f: Vec<_> = field.chunks(vol).map(|s| fat_fraction(s, *ff)).collect();
            table(b * d * h, w, v.threads, |r, row: &mut [f32]| {
                for (g, &v) in row.iter_mut().zip(&field[r * w..]) {
                    *g = fat_gain(to_f[r / (d * h)](v), p.phase);
                }
            })
        }
    }?;
    let samples = gain.len() / vol;
    scale_rows(v, x, out, |[s, _, k, j], g| {
        g.copy_from_slice(&gain[(((s % samples) * d + k) * h + j) * w..][..w]);
    })
}

/// The excited thickness (mm), as the owner's `_thickness_mm`.
fn thickness_mm(v: &Vol) -> Result<f64> {
    let g = v.geom;
    if g.mode == Mode::Volume3d {
        return Ok(v.shape[2] as f64 * g.voxel_mm.map_or(1.0, |m| m[0]));
    }
    let (None, Some([pitch, ..])) = (g.slice_thickness_mm, g.voxel_mm) else {
        return Ok(g.slice_thickness_mm.unwrap_or(DEFAULT_THICKNESS_MM));
    };
    let (gap, thk) = (g.slice_gap_mm, pitch - g.slice_gap_mm);
    if thk <= 0.0 {
        return Err(Error::Value(format!(
            "{VOIDS}: derived slice thickness voxel_mm[0] - slice_gap_mm = {thk:?} mm is not \
             positive (voxel_mm[0]={pitch:?}, slice_gap_mm={gap:?}); set slice_thickness_mm"
        )));
    }
    Ok(thk)
}

impl VolRun for FlowVoids {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let te = positive(VOIDS, "te_ms", &self.te_ms)?;
        if v.theta <= 0.0 {
            return wrap(ChemPlan::Input);
        }
        let u = v.ctx.draw("rand", Kind::Uniform, v.shape[0], N_DRAWS)?;
        let vessels = vessels(VOIDS, v, &u)?;
        let lost = washed_out(v.theta * self.max_velocity_cm_s, te, thickness_mm(v)?);
        wrap(ChemPlan::Voids(VoidPlan { vessels, lost }))
    }
}

pub(super) fn voids<E: Parts>(p: &VoidPlan, v: &Vol, x: &[E], out: &mut [E]) -> Result<()> {
    scale_rows(v, x, out, |[b, c, k, j], g| {
        for (i, g) in g.iter_mut().enumerate() {
            *g = 1.0 - p.vessels.at([b, c, k, j, i], v.shape) * p.lost;
        }
    })
}
