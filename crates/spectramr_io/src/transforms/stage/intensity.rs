//! `ZNormalization`, `Noise` and `RandomNoise` (`data/volumes/intensity.py`) on the scalar images
//! a transform selects, over `transforms::intensity` and the `promote` rules: z-normalisation
//! computes in float32, noise keeps float64. `RandomNoise` draws per image `"RandomNoise.mean"`,
//! `".std"` (one uniform each) and `".seed"` (below 2^31) and records its twin `Noise` with the
//! three per-image maps. Peak memory: one output and one float32 promotion per image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::rng::Stream;
use super::super::super::sample::args::{Args, Opt, Spec, Ty, number_of, wide_of};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::intensity::{add_noise, znorm};
use super::super::promote::{Work, working};
use super::planned::{Twin, twin_call};
use super::{
    Drawn, ItemDesc, PerImage, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec,
    mask_of, per_image, put, select_of,
};

/// A new float array of `x`'s shape (float32, or float64 when `keep_f64` keeps it) filled by
/// `f32_fill` or `f64_fill` over the promoted voxels, with the fill's result.
pub fn on_work<R>(
    x: &Array<'_>,
    keep_f64: bool,
    f32_fill: impl FnOnce(&[f32], &mut [f32]) -> Result<R>,
    f64_fill: impl FnOnce(&[f64], &mut [f64]) -> Result<R>,
) -> Result<(Array<'static>, R)> {
    match working(x.dtype(), x.bytes(), keep_f64)? {
        Work::F32(src) => {
            let mut out = Array::zeros::<f32>(x.shape())?;
            let r = f32_fill(&src, out.view_mut::<f32>()?)?;
            Ok((out, r))
        }
        Work::F64(src) => {
            let mut out = Array::zeros::<f64>(x.shape())?;
            let r = f64_fill(src, out.view_mut::<f64>()?)?;
            Ok((out, r))
        }
    }
}

pub struct ZNormalization {
    pub select: Select,
    /// Per image, the bool mask (as bytes) of the voxels the statistics use.
    pub masks: Option<Vec<(String, Array<'static>)>>,
    /// `zero_std = "add_eps"`: divide by `std + eps`; `None` (`"refuse"`) raises at std 0.
    pub eps: Option<f64>,
}

impl Stage for ZNormalization {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let image = s.image(&name)?;
            let x = image.data();
            let mask = mask_of(&self.masks, &name, x.shape())?;
            let (t, eps) = (ctx.threads, self.eps);
            let (out, ok) = on_work(
                x,
                false,
                |src, dst| znorm(src, mask, eps, dst, t),
                |src, dst| znorm(src, mask, eps, dst, t),
            )?;
            if !ok {
                let path = image.meta.iter().find(|(k, _)| k == "path").map(|(_, v)| v);
                let path = match path {
                    Some(Meta::Str(p)) => p.as_str(),
                    _ => "None",
                };
                return Err(Error::Runtime(format!(
                    "Standard deviation is 0 for masked values in image \"{name}\" ({path})"
                )));
            }
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct Noise {
    pub mean: PerImage<f64>,
    pub std: PerImage<f64>,
    pub seed: PerImage<u64>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for Noise {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let (mean, std) = (self.mean.get(&name)? as f32, self.std.get(&name)? as f32);
            let noise = Stream::from_owner_seed(self.seed.get(&name)?);
            let (t, neg) = (ctx.threads, self.invert);
            let (out, ()) = on_work(
                s.image(&name)?.data(),
                true,
                |src, dst| add_noise(src, &noise, mean, std, neg, dst, t),
                |src, dst| add_noise(src, &noise, mean, std, neg, dst, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomNoise {
    pub mean_range: (f64, f64),
    pub std_range: (f64, f64),
    pub select: Select,
    pub record: bool,
}

impl RandomNoise {
    /// One item's draws and the `Noise` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<Noise>>> {
        let names = item.names(&self.select, true);
        if names.is_empty() {
            return Ok(None);
        }
        let (mut means, mut stds, mut seeds) = (Vec::new(), Vec::new(), Vec::new());
        for _ in &names {
            let (lo, hi) = self.mean_range;
            means.push(ctx.uniform("RandomNoise.mean", 1, lo, hi)?[0]);
            let (lo, hi) = self.std_range;
            stds.push(ctx.uniform("RandomNoise.std", 1, lo, hi)?[0]);
            seeds.push(ctx.below("RandomNoise.seed", 1 << 31, 1)?[0]);
        }
        let float = |v: &f64| Meta::Float(*v);
        let drawn = vec![
            ("mean".into(), per_image(&names, &means, float)),
            ("std".into(), per_image(&names, &stds, float)),
            (
                "seed".into(),
                per_image(&names, &seeds, |v| Meta::Int(*v as i64)),
            ),
        ];
        let by = |v: Vec<f64>| PerImage::By(names.iter().cloned().zip(v).collect());
        let stage = Noise {
            mean: by(means),
            std: by(stds),
            seed: PerImage::By(names.iter().cloned().zip(seeds).collect()),
            invert: false,
            select: self.select.clone(),
        };
        Ok(Some(Twin {
            name: "Noise",
            stage,
            images: names,
            drawn,
            fixed: vec![("invert".into(), Meta::Bool(false))],
        }))
    }
}

impl Stage for RandomNoise {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(twin_call(self.twin(item, ctx)?, item))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        match self.twin(&ItemDesc::of(s), ctx)? {
            Some(twin) => twin.run(self.record, s, ctx),
            None => Ok(()),
        }
    }
}

impl StageSpec for Noise {
    const SPEC: Spec = Spec {
        name: "Noise",
        options: &[
            Opt::required("mean", Ty::Any),
            Opt::required("std", Ty::Any),
            Opt::required("seed", Ty::Any),
            Opt::required("invert", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Noise {
            mean: a.per_image("mean", Ty::Number, number_of)?,
            std: a.per_image("std", Ty::Number, number_of)?,
            seed: a.per_image("seed", Ty::Int, wide_of)?,
            invert: a.flag("invert")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomNoise {
    const SPEC: Spec = Spec {
        name: "RandomNoise",
        options: &[
            Opt::required("mean_range", Ty::Any),
            Opt::required("std_range", Ty::Any),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(RandomNoise {
            mean_range: a.range("mean_range")?,
            std_range: a.range("std_range")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}
