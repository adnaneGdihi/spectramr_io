//! `Resample`, `Resize` and `RandomAnisotropy` (`data/volumes/{resample,resize,anisotropy}.py`).
//! Resample keeps the dtype (labels stay bitwise) and resamples with `kernels::interp` onto a
//! spacing or a `(shape, affine)` grid, or another image's grid; `antialias` smooths an
//! intensity image first and returns float32. Resize resamples to the spacing that gives its
//! target shape and, when rounding misses it, fixes the shape with a centred `CropOrPad`.
//! RandomAnisotropy draws an axis and a factor, downsamples (nearest) and resamples back onto the
//! first image's grid. Peak memory: one output image at a time.

use super::super::super::core::dtype::DType;
use super::super::super::core::dtype::{Sample, cast, cast_mut};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::kernels::interp::{self, Pixel};
use super::super::super::sample::array::Array;
use super::super::super::sample::itk_grid::affine_of;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::warp::{Target, resample_antialiased, resample_grids};
use super::crop_pad::{CropOrPad, Pad, PadSpec};
use super::{Planned, Select, Stage, StageCtx, Warning, put};

pub enum Onto {
    Fixed(Target),
    /// The grid of the subject's image of that name.
    Image(String),
}

fn resample_t<T: Pixel + Sample>(
    x: &Array<'_>,
    out: &mut [u8],
    c: usize,
    g: &(interp::Grid, interp::Grid),
    it: interp::Interp,
    t: usize,
) -> Result<()> {
    let s = cast::<T>(x.bytes(), x.len())?;
    let d = cast_mut::<T>(out, c * g.1.len().unwrap_or(0))?;
    interp::resample_threads(s, &g.0, d, &g.1, c, &[], it, 0.0, t)
}

/// `x` (`(C, X, Y, Z)`, RAS `affine`) resampled onto `target`, and the output affine.
pub fn resampled(
    x: &Array<'_>,
    affine: &Affine,
    interp: &str,
    target: &Target,
    antialias: bool,
    t: usize,
) -> Result<(Array<'static>, Affine)> {
    let s = x.shape();
    let (c, size) = (s[0], [s[1], s[2], s[3]]);
    let g = resample_grids(affine, size, target)?;
    let it = interp::interp_of(interp)?;
    let out_shape = [c, g.1.size[0], g.1.size[1], g.1.size[2]];
    let dt = x.dtype();
    let mut out = Array::zeros_of(if antialias { DType::F32 } else { dt }, &out_shape)?;
    macro_rules! go {
        ($T:ty) => {
            if antialias {
                let d = out.view_mut::<f32>()?;
                resample_antialiased(cast::<$T>(x.bytes(), x.len())?, &g.0, d, &g.1, c, it, t)?
            } else {
                resample_t::<$T>(x, out.bytes_mut()?, c, &g, it, t)?
            }
        };
    }
    match dt {
        DType::F32 => go!(f32),
        DType::F64 => go!(f64),
        DType::I8 => go!(i8),
        DType::U8 => go!(u8),
        DType::I16 => go!(i16),
        DType::I32 => go!(i32),
        DType::I64 => go!(i64),
        other => return Err(pixel_type_refusal(other)),
    }
    Ok((out, affine_of(&g.1)))
}

/// The host's refusal of a dtype SimpleITK does not round-trip.
pub fn pixel_type_refusal(d: DType) -> Error {
    Error::Type(format!(
        "Resample takes float32, float64, int8, uint8, int16, int32 or int64 data (SimpleITK's \
         pixel types the owner round-trips unchanged), got {}",
        d.torch_name()
    ))
}

/// The host's error for `Resample("<n>")` when the subject has no image `n`.
pub fn missing_target(n: &str) -> Error {
    Error::Value(format!(
        "Image name \"{n}\" not found in subject. If \"{n}\" is a path, it does not exist or \
         permission has been denied"
    ))
}

pub struct Resample {
    pub onto: Onto,
    /// The image the target names (`Resample("t1")`, or an image object of the subject).
    pub skip: Option<String>,
    pub image_interp: String,
    pub label_interp: String,
    pub scalars_only: bool,
    pub antialias: bool,
    pub select: Select,
}

impl Resample {
    fn target(&self, s: &Subject<'_>) -> Result<Target> {
        match &self.onto {
            Onto::Fixed(Target::Spacing(v)) => Ok(Target::Spacing(*v)),
            Onto::Fixed(Target::Grid(n, a)) => Ok(Target::Grid(*n, *a)),
            Onto::Image(n) => {
                let i = s.image(n).map_err(|_| missing_target(n))?;
                Ok(Target::Grid(i.spatial_shape(), *i.affine()))
            }
        }
    }
}

impl Stage for Resample {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, false) {
            if self.skip.as_deref() == Some(name.as_str()) {
                continue;
            }
            let image = s.image(&name)?;
            let (interp, antialias) = if super::is_scalar(image) {
                (&self.image_interp, self.antialias)
            } else if self.scalars_only {
                continue;
            } else {
                (&self.label_interp, false)
            };
            let target = self.target(s)?;
            let image = s.image(&name)?;
            let (out, a) = resampled(
                image.data(),
                image.affine(),
                interp,
                &target,
                antialias,
                ctx.threads,
            )?;
            put(s, &name, out)?;
            s.image_mut(&name)?.set_affine(a);
        }
        Ok(())
    }
}

fn floats(v: &[f64]) -> Meta {
    Meta::Tuple(v.iter().map(|&x| Meta::Float(x)).collect())
}

/// Resize's warning when the resampled shape misses the target.
pub fn resize_miss(now: [usize; 3], so: [usize; 3]) -> String {
    let shown: Vec<String> = so.iter().map(|v| format!("np.int64({v})")).collect();
    let now_f = now.map(|v| v as f64);
    format!(
        "Output shape {} != target shape ({}). Fixing with CropOrPad",
        pyrepr::tuple(&now_f, true),
        shown.join(", ")
    )
}

pub struct Resize {
    pub target: [i64; 3],
    pub image_interp: String,
    pub label_interp: String,
    pub select: Select,
    pub record: bool,
}

impl Stage for Resize {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let (si, sp) = (s.spatial_shape()?, s.spacing()?);
        let so: [usize; 3] = [0, 1, 2].map(|a| {
            if self.target[a] == -1 {
                si[a]
            } else {
                self.target[a] as usize
            }
        });
        let spacing = [0, 1, 2].map(|a| si[a] as f64 / so[a] as f64 * sp[a]);
        let (image_interp, label_interp) = (self.image_interp.clone(), self.label_interp.clone());
        let select = self.select.clone();
        let onto = Onto::Fixed(Target::Spacing(spacing));
        Resample {
            onto,
            skip: None,
            image_interp,
            label_interp,
            scalars_only: false,
            antialias: false,
            select,
        }
        .apply(s, ctx)?;
        if self.record {
            let target = Meta::Floats {
                shape: vec![3],
                values: spacing.to_vec(),
                f32: false,
            };
            s.add_stage("Resample", vec![("target".into(), target)]);
        }
        let now = s.spatial_shape()?;
        if now == so {
            return Ok(());
        }
        ctx.warnings.push(Warning {
            message: resize_miss(now, so),
        });
        let pad = Pad {
            bounds: [0; 6],
            mode: PadSpec::Number(0.0),
            select: self.select.clone(),
        };
        let target = so.map(|v| Some(v as f64));
        let units = "voxels".into();
        CropOrPad {
            target,
            units,
            only_crop: false,
            only_pad: false,
            random: false,
            pad,
            fixed: None,
            record: self.record,
        }
        .apply(s, ctx)
    }
}

pub struct RandomAnisotropy {
    pub axes: Vec<usize>,
    pub range: (f64, f64),
    pub image_interp: String,
    pub scalars_only: bool,
    pub select: Select,
    pub record: bool,
}

impl Stage for RandomAnisotropy {
    fn planned(&self) -> Planned {
        Planned::Refused("its draws have no device plan")
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let mut axes = self.axes.clone();
        let first = s.images(false)[0].1;
        if first.is_2d() && axes.contains(&2) {
            let shown = pyrepr::tuple(&axes.iter().map(|&a| a as f64).collect::<Vec<_>>(), true);
            ctx.warnings.push(Warning {
                message: format!("Input image is 2D, but \"2\" is in axes: {shown}"),
            });
            axes.retain(|&a| a != 2);
        }
        let axis = axes[ctx.below("RandomAnisotropy.axis", axes.len() as u64, 1)?[0] as usize];
        let ds = ctx.uniform(
            "RandomAnisotropy.downsampling",
            1,
            self.range.0,
            self.range.1,
        )?[0];
        let mut spacing = s.spacing()?;
        spacing[axis] *= ds;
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
            let a = Meta::Floats {
                shape: vec![4, 4],
                values: affine.iter().flatten().copied().collect(),
                f32: false,
            };
            s.add_stage(
                "Resample+",
                vec![("target".into(), Meta::Tuple(vec![ints, a]))],
            );
        }
        Ok(())
    }
}
