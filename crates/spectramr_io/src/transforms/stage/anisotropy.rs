//! `RandomAnisotropy` (`data/volumes/anisotropy.py`): draws an axis and a factor, downsamples each
//! image to that spacing (nearest) and resamples it back onto the first image's grid. The device
//! kernel goes back onto each image's own grid, so a device chain needs the item's images on one.
//! Peak memory: one output image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::{Interp, interp_of};
use super::super::super::sample::image::Kind;
use super::super::super::sample::itk_grid::{affine_of, grid_of};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::warp::Target;
use super::planned::{affine_option, landed};
use super::resample::{Onto, Resample};
use super::{Drawn, ImageDesc, ItemDesc, Planned, Published, Select, Stage, StageCtx, Warning};

pub struct RandomAnisotropy {
    pub axes: Vec<usize>,
    pub range: (f64, f64),
    pub image_interp: String,
    pub scalars_only: bool,
    pub select: Select,
    pub record: bool,
}

fn floats(v: &[f64]) -> Meta {
    Meta::Tuple(v.iter().map(|&x| Meta::Float(x)).collect())
}

impl RandomAnisotropy {
    /// The downsampled spacing drawn for an item.
    fn spacing(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<[f64; 3]> {
        let mut axes = self.axes.clone();
        let first = &item.0[0];
        if first.is_2d() && axes.contains(&2) {
            let shown = pyrepr::tuple(&axes.iter().map(|&a| a as f64).collect::<Vec<_>>(), true);
            ctx.warnings.push(Warning {
                message: format!("Input image is 2D, but \"2\" is in axes: {shown}"),
            });
            axes.retain(|&a| a != 2);
        }
        let axis = axes[ctx.below("RandomAnisotropy.axis", axes.len() as u64, 1)?[0] as usize];
        let (low, high) = self.range;
        let factor = ctx.uniform("RandomAnisotropy.downsampling", 1, low, high)?[0];
        let mut spacing = first.spacing();
        spacing[axis] *= factor;
        Ok(spacing)
    }

    fn touched<'a>(&self, item: &ItemDesc<'a>) -> Vec<ImageDesc<'a>> {
        let mut images = item.selected(&self.select, false);
        images.retain(|i| !(self.scalars_only && i.kind == Kind::Label));
        images
    }
}

impl Stage for RandomAnisotropy {
    fn planned(&self) -> Planned {
        match interp_of(&self.image_interp) {
            Ok(Interp::BSpline) => {
                Planned::Refused("its B-spline image interpolation has no device kernel")
            }
            _ => Planned::Draws,
        }
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        let first = &item.0[0];
        let same = |i: &ImageDesc<'_>| i.size() == first.size() && i.affine == first.affine;
        if let Some(i) = item.0.iter().find(|i| !same(i)) {
            return Err(Error::Unsupported(format!(
                "RandomAnisotropy on the device resamples images on one grid, and '{}' and '{}' \
                 have two",
                first.name, i.name
            )));
        }
        let target = floats(&self.spacing(item, ctx)?);
        let calls = self.touched(item).into_iter().map(|i| {
            let mut own = vec![("target".into(), target.clone()), affine_option(i.affine)];
            if i.kind == Kind::Label {
                own.push(("image_interpolation".into(), Meta::Str("nearest".into())));
            }
            (i.name.to_owned(), own, None)
        });
        Ok(Drawn::Images(calls.collect()))
    }

    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        let back = |i: ImageDesc<'_>| {
            let affine = landed(affine_of(&grid_of(i.affine, i.size())), i.affine);
            (i.name.to_owned(), affine)
        };
        Ok(Published {
            affines: self.touched(item).into_iter().map(back).collect(),
            entries: Vec::new(),
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let spacing = self.spacing(&ItemDesc::of(s), ctx)?;
        s.spacing()?;
        let first = s.images(false)[0].1;
        let (shape, affine) = (first.spatial_shape(), *first.affine());
        let step = |onto, interp: &str| Resample {
            onto,
            skip: None,
            image_interp: interp.into(),
            label_interp: "nearest".into(),
            scalars_only: self.scalars_only,
            antialias: false,
            select: self.select.clone(),
        };
        step(Onto::Fixed(Target::Spacing(spacing)), "nearest").apply(s, ctx)?;
        if self.record {
            s.add_stage("Resample", vec![("target".into(), floats(&spacing))]);
        }
        step(Onto::Fixed(Target::Grid(shape, affine)), &self.image_interp).apply(s, ctx)?;
        if self.record {
            let ints = Meta::Tuple(shape.iter().map(|&v| Meta::Int(v as i64)).collect());
            let grid = Meta::Tuple(vec![ints, affine_option(&affine).1]);
            s.add_stage("Resample+", vec![("target".into(), grid)]);
        }
        Ok(())
    }
}
