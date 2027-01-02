//! `offres_blur_noncartesian` in 3-D (`offres_blur_volume`): the off-resonance field varies along
//! every axis, and the trajectory is a stack of stars, one golden-angle radial plane per partition.
//! A fully sampled kz factorises exactly, so each slice is the 2-D time-segmented NUFFT of
//! [`super::super::super::offres_blur`] under its own plane of the field, and no 3-D NUFFT is needed.
//!
//! The field is the seeded smooth one (`rand`, 16 uniforms per sample) or `b0_map_hz`
//! `(B or 1, 1 or C, D, H, W)`, either one scaled to unit peak over the volume. A multislice stack is
//! the per-slice fold: one 2-D field for every slice. Equivalence: the 2-D kernel's. Peak memory: the
//! field, and per thread one slice's phase tables and grids.

use super::super::super::super::core::error::{Error, Result};
use super::super::super::C32;
use super::super::super::inputs::InputShapes;
use super::super::super::offres::OffresBlur;
use super::super::super::offres_blur::Blur;
use super::super::super::offres_inputs::{counts, readout, unit_map};
use super::super::fields::{smooth_draws, smooth_from};
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::{ChemPlan, wrap};

pub(crate) struct OffresPlan {
    pub blur: Blur,
    pub field: OffresField,
}

/// The unit-peak field.
pub(crate) enum OffresField {
    /// `[B, maps, D, H, W]`, `maps` 1 or C.
    Map { values: Vec<f32>, maps: usize },
    /// The smooth field of 16 uniforms a sample.
    Seeded(Vec<f32>),
}

/// The channels of the `b0_map_hz` input (1 without one), its shape checked.
fn maps(v: &Vol) -> Result<usize> {
    let Some(m) = v.ctx.inputs.get("b0_map_hz") else {
        return Ok(1);
    };
    let [b, c, d, h, w] = v.shape;
    match m.shape[..] {
        [mb, mc, md, mh, mw]
            if (mb == 1 || mb == b) && (mc == 1 || mc == c) && [md, mh, mw] == [d, h, w] =>
        {
            Ok(mc)
        }
        _ => Err(Error::Value(format!(
            "b0_map_hz must be (B|1, 1|C, {d}, {h}, {w}), got {:?}",
            m.shape
        ))),
    }
}

impl VolRun for OffresBlur {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let [b, c, d, h, w] = v.shape;
        let inputs = v.ctx.inputs;
        // The 2-D rule sizes the trajectory; the map's shape is the volume's.
        let shapes = InputShapes::from(inputs).without("b0_map_hz");
        let n = counts(self, [b, c, h, w], &shapes)?;
        let read = readout(self, &n, inputs)?;
        let maps = maps(v)?;
        let field = match unit_map(b, maps * d * h * w, inputs)? {
            Some(values) => OffresField::Map { values, maps },
            None => OffresField::Seeded(smooth_draws(v.ctx, b)?),
        };
        if v.theta == 0.0 {
            return wrap(ChemPlan::Input);
        }
        let blur = Blur::new(self.max_cycles, v.theta, n, read)?;
        wrap(ChemPlan::Offres(Box::new(OffresPlan { blur, field })))
    }
}

pub(super) fn run(p: &OffresPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let seeded: Vec<f32>;
    let (field, maps) = match &p.field {
        OffresField::Map { values, maps } => (values, *maps),
        OffresField::Seeded(u) => {
            seeded = smooth_from(u, [b, d, h, w]);
            (&seeded, 1)
        }
    };
    out.copy_from_slice(x);
    // Group `(sample, map, slice)`: the planes that share that plane of the field.
    let mut groups: Vec<Vec<&mut [C32]>> = Vec::new();
    groups.resize_with(b * maps * d, Vec::new);
    for (i, plane) in out.chunks_exact_mut(h * w).enumerate() {
        let (s, coil, k) = (i / (c * d), i / d % c, i % d);
        groups[(s * maps + coil % maps) * d + k].push(plane);
    }
    let unit = |f: usize| Ok(field[f * h * w..][..h * w].to_vec());
    p.blur.run([h, w], groups, unit, v.threads)
}
