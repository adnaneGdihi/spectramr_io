//! Bookkeeping members of the chain that touch no voxel (`acquired_extent.py`,
//! `chain_bookkeeping.py`, `geometric.py::EnsureSpatialConsistency`).
//!
//! - `StampAcquiredExtent`: `acquired_extent = int64 (0, 0, 0, nx, ny, nz)` of the first image's
//!   spatial shape (not the subject's checked shape, as the owner), then a sync.
//! - `RefuseSpatialAugmentationOfPaddedSlice`: the owner's two `ValueError`s, same text.
//! - `NoOp`, `SyncSubjectAttributes` (a sync only).
//! - `KSpaceToInput`: `input` (and `target` when absent) become `ScalarImage`s over the data and
//!   affine of the k-space of [`acquired_source`]; nothing when there is none, and no `target` from
//!   an item's own measurement. The owner's debug log line for the first case is not emitted.
//! - `EnsureSpatialConsistency`: every image is a new image of its kind over the same data with
//!   the reference affine, then a sync.
//!
//! New images share the data of the image they come from (the hand-back reuses its tensor).
//! Peak memory: the six-element stamp.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Image, Kind};
use super::super::stage::{Stage, StageCtx};
use super::acquired_source::acquired_source;

pub const ACQUIRED_EXTENT_KEY: &str = "acquired_extent";

/// The first image's spatial shape (`_grid_shape`).
fn grid(s: &Subject<'_>) -> Result<[usize; 3]> {
    s.images(false)
        .first()
        .map(|(_, i)| i.spatial_shape())
        .ok_or_else(|| {
            Error::Value("an acquired-extent stamp needs a subject with at least one image".into())
        })
}

pub struct StampAcquiredExtent;

impl Stage for StampAcquiredExtent {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let g = grid(s)?;
        let stamp = vec![0, 0, 0, g[0] as i64, g[1] as i64, g[2] as i64];
        s.insert_array(
            ACQUIRED_EXTENT_KEY,
            Array::owned::<i64>(&[6], stamp)?,
            false,
        );
        s.request_sync();
        Ok(())
    }
}

pub struct RefuseSpatialAugmentationOfPaddedSlice;

impl Stage for RefuseSpatialAugmentationOfPaddedSlice {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let Some((stamp, _)) = s.array(ACQUIRED_EXTENT_KEY) else {
            return Err(Error::Value(format!(
                "subject carries no '{ACQUIRED_EXTENT_KEY}' stamp to check"
            )));
        };
        let v: Vec<f64> = stamp.view::<i64>()?.iter().map(|&x| x as f64).collect();
        let g: Vec<f64> = grid(s)?.iter().map(|&x| x as f64).collect();
        let (offset, size) = v.split_at(v.len().min(3));
        if offset != [0.0; 3] || size != g.as_slice() {
            return Err(Error::Value(format!(
                "a spatial augmentation ran on a zero-padded slice (acquisition {} in a {} grid); \
                 the twin runs on the acquired region only, which the augmentation has moved. \
                 Disable spatial augmentation for this arm, or serve slices at least \
                 data.sampling.patch_size.",
                pyrepr::tuple(size, true),
                pyrepr::tuple(&g, true)
            )));
        }
        Ok(())
    }
}

pub struct NoOp;

impl Stage for NoOp {
    fn apply(&self, _s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        Ok(())
    }
}

pub struct SyncSubjectAttributes;

impl Stage for SyncSubjectAttributes {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        s.request_sync();
        Ok(())
    }
}

/// A new image over `source`'s data (shared, not copied) with `affine` and `kind`.
fn alias<'a>(source: &Image<'a>, affine: Affine, kind: Kind) -> Result<Image<'a>> {
    Image::held(source.data().clone(), affine, kind, source.domain)
}

pub const KSPACE_TO_INPUT: &str = "_KSpaceToInputTransform";

pub struct KSpaceToInput;

impl Stage for KSpaceToInput {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let Some(from) = acquired_source(KSPACE_TO_INPUT, |k| s.contains(k))? else {
            return Ok(());
        };
        let source = s.image(from.key)?;
        let input = alias(source, *source.affine(), Kind::Scalar)?;
        let target = (!s.contains("target") && !from.own())
            .then(|| alias(source, *source.affine(), Kind::Scalar))
            .transpose()?;
        s.insert("input".into(), Entry::Image(input));
        if let Some(t) = target {
            s.insert("target".into(), Entry::Image(t));
        }
        s.request_sync();
        Ok(())
    }
}

pub struct EnsureSpatialConsistency {
    pub affine: Affine,
}

impl Stage for EnsureSpatialConsistency {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        for name in names {
            let image = s.image(&name)?;
            let new = alias(image, self.affine, image.kind)?;
            s.insert(name, Entry::Image(new));
        }
        s.request_sync();
        Ok(())
    }
}
