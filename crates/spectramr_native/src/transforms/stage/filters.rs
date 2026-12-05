//! `Blur`, `RandomBlur` and `RescaleIntensity` (`data/volumes/{noise,rescale}.py`) on the scalar
//! images a transform selects. Blur is scipy's `gaussian_filter` per channel (`kernels::conv`,
//! reflect, truncate 4; float32 and float64 data only, as scipy filters in the data's dtype), the
//! standard deviations in mm divided by the image's spacing. `RandomBlur` draws three uniforms
//! per image (`"RandomBlur"`) inside its six-number range and records its twin. Rescale runs the
//! owner's percentile, clip and affine map; an empty mask or a constant image warns and keeps the
//! data. Peak memory: one output (and one float32 promotion) per image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::conv::{ExtendMode, gaussian_filter_threads};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::rescale::{Rescaled, rescale};
use super::intensity::on_work;
use super::{PerImage, Select, Stage, StageCtx, Warning, mask_of, per_image, put};

fn blur_channels<T: Real>(
    src: &[T],
    dst: &mut [T],
    shape: &[usize],
    sigmas: &[[f64; 3]],
    t: usize,
) -> Result<()> {
    let n = shape[1] * shape[2] * shape[3];
    for (c, s) in sigmas.iter().enumerate() {
        let (a, b) = (&src[c * n..(c + 1) * n], &mut dst[c * n..(c + 1) * n]);
        gaussian_filter_threads::<T>(a, b, &shape[1..], s, 4.0, ExtendMode::Reflect, t)?;
    }
    Ok(())
}

pub struct Blur {
    /// Per image, one standard deviation for every axis or three, in mm.
    pub std: PerImage<Vec<f64>>,
    pub select: Select,
}

impl Stage for Blur {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let image = s.image(&name)?;
            let x = image.data();
            let dt = x.dtype().name();
            if dt != "float32" && dt != "float64" {
                return Err(Error::Unsupported(format!(
                    "Blur of torch.{dt} data is not implemented by spectramr.data.plane (scipy \
                     filters it in that dtype); convert it to float32 or float64 first"
                )));
            }
            let std = self.std.get(&name)?;
            let mm = |a: usize| if std.len() == 1 { std[0] } else { std[a] };
            let sp = image.spacing();
            let sigma = [mm(0) / sp[0], mm(1) / sp[1], mm(2) / sp[2]];
            let sigmas = vec![sigma; image.num_channels()];
            let (shape, t) = (x.shape().to_vec(), ctx.threads);
            let (out, ()) = on_work(
                x,
                true,
                |a, b| blur_channels(a, b, &shape, &sigmas, t),
                |a, b| blur_channels(a, b, &shape, &sigmas, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomBlur {
    pub ranges: [f64; 6],
    pub select: Select,
    pub record: bool,
}

impl Stage for RandomBlur {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        if names.is_empty() {
            return Ok(());
        }
        let r = self.ranges;
        let mut stds = Vec::with_capacity(names.len());
        for _ in &names {
            let u = ctx.uniform("RandomBlur", 3, 0.0, 1.0)?;
            stds.push(
                (0..3)
                    .map(|a| r[2 * a] + (r[2 * a + 1] - r[2 * a]) * u[a])
                    .collect(),
            );
        }
        let twin = Blur {
            std: PerImage::By(names.iter().cloned().zip(stds.iter().cloned()).collect()),
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let tuple = |v: &Vec<f64>| Meta::Tuple(v.iter().map(|&x| Meta::Float(x)).collect());
            s.add_stage(
                "Blur",
                vec![("std".into(), per_image(&names, &stds, tuple))],
            );
        }
        Ok(())
    }
}

pub struct RescaleIntensity {
    pub percentiles: [f64; 2],
    pub out_min_max: (f64, f64),
    pub in_min_max: Option<(f64, f64)>,
    pub masks: Option<Vec<(String, Array<'static>)>>,
    pub select: Select,
}

impl Stage for RescaleIntensity {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let x = s.image(&name)?.data();
            let dt = x.dtype().name();
            if dt == "float16" || dt == "bfloat16" {
                return Err(Error::Type(format!(
                    "RescaleIntensity computes in float32 or float64 and got torch.{dt}, a held \
                     precision. A loader chain lifts held data at its entry; called on its own, \
                     lift it first."
                )));
            }
            let mask = mask_of(&self.masks, &name, x.shape())?;
            let (p, i, o, t) = (
                self.percentiles,
                self.in_min_max,
                self.out_min_max,
                ctx.threads,
            );
            let (out, status) = on_work(
                x,
                true,
                |a, b| rescale(a, mask, p, i, o, b, t),
                |a, b| rescale(a, mask, p, i, o, b, t),
            )?;
            let why = match status {
                Rescaled::Done => {
                    put(s, &name, out)?;
                    continue;
                }
                Rescaled::EmptyMask => "the mask to compute the statistics is empty",
                Rescaled::Constant => "all the intensity values are the same",
            };
            ctx.warnings.push(Warning {
                message: format!("Rescaling image \"{name}\" not possible because {why}"),
            });
        }
        Ok(())
    }
}
