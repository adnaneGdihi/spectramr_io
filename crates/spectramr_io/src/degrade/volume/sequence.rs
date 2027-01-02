//! The 3-D realisations of `fov_foldover`, `tse_t2_blur` and `t1_shot_blur`
//! (`catalogue/sequence_fov.py`, `sequence_tse.py`, `sequence_t1.py`). The blurs weigh the
//! `(kz, ky)` lines of the 3-D k-space, ranked by the geometry's `line_order` (`order` overrides
//! it), and run as [`KspacePlan::Lines`]. `fov_foldover` folds kz and/or ky in the image
//! (`axes`), both supports taken from the input, with the 2-D kernel on `(B, C, D, H W)` and
//! `(B, C D, H, W)`; a real input keeps its sign, as the owner's `.real`.

use super::super::super::core::error::Result;
use super::super::DataMut;
use super::super::fold::{FovFoldover, fold_axes, fold_lines, shrink_of, supports};
use super::super::sequence::{
    Lines, T1ShotBlur, TseT2Blur, t1_options, t1_weights, tse_options, tse_weights,
};
use super::geometry::{Geometry, LineOrder};
use super::kspace::lines_mask;
use super::plan::VolPlan;
use super::timing::line_ranks;
use super::{Vol, VolRun};

/// `ordered_line_times` of a volume: each `(kz, ky)` line's rank, and the inner-loop length.
fn volume_lines(v: &Vol, centric: Option<bool>) -> Result<Lines> {
    let [_, _, d, h, _] = v.shape;
    let line_order = match centric {
        Some(true) => LineOrder::Centric,
        Some(false) => LineOrder::Linear,
        None => v.geom.line_order,
    };
    let geom = Geometry {
        line_order,
        ..v.geom.clone()
    };
    let (_, rank) = line_ranks(&geom, d, h)?;
    Ok(Lines {
        rank: rank.into_iter().map(|r| r as usize).collect(),
        inner: if line_order == LineOrder::KzInner {
            d
        } else {
            h
        },
        centre: (d / 2) * h + h / 2,
    })
}

impl VolRun for TseT2Blur {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (etl, esp, order) = tse_options(self)?;
        if v.theta == 0.0 {
            return Ok(None);
        }
        let lines = volume_lines(v, order)?;
        let w = tse_weights(v.theta, (etl, esp), self.max_train_over_t2, &lines)?;
        lines_mask(w, 1)
    }
}

impl VolRun for T1ShotBlur {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let opts = t1_options(self)?;
        if v.theta == 0.0 {
            return Ok(None);
        }
        let lines = volume_lines(v, opts.order)?;
        let w = t1_weights(v.theta, &opts, self.max_train_over_t1, &lines)?;
        lines_mask(w, 1)
    }
}

/// Which axes fold and by what factor of the object's extent.
#[derive(Clone, Copy)]
pub(crate) struct FoldPlan {
    pub kz: bool,
    pub ky: bool,
    pub shrink: f32,
}

impl VolRun for FovFoldover {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (kz, ky) = fold_axes(self)?;
        let [_, _, d, h, _] = v.shape;
        // A one-line axis has nothing to fold.
        let (kz, ky) = (kz && d > 1, ky && h > 1);
        if v.theta == 0.0 || !(kz || ky) {
            return Ok(Some(VolPlan::Same));
        }
        Ok(Some(VolPlan::Fold(FoldPlan {
            kz,
            ky,
            shrink: shrink_of(self, v.theta),
        })))
    }
}

/// Fold `data`, which holds the input, in place.
pub(crate) fn run_fold(p: FoldPlan, v: &Vol, mut data: DataMut) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let (kz, ky) = ([b, c, d, h * w], [b, c * d, h, w]);
    // Both supports come from the input, before either fold.
    let sup_z = p.kz.then(|| supports(&data, kz));
    let sup_y = p.ky.then(|| supports(&data, ky));
    for (shape, sup) in [(kz, sup_z), (ky, sup_y)] {
        if let Some(sup) = sup {
            fold_lines(data.reborrow(), shape, &sup, p.shrink, v.threads)?;
        }
    }
    Ok(())
}
