//! `Resample` and `Resize` (`data/volumes/{resample,resize}.py`).
//! Resample keeps the dtype (labels stay bitwise) and resamples with `kernels::interp` onto a
//! spacing or a `(shape, affine)` grid, or another image's grid; `antialias` smooths an
//! intensity image first and returns float32. Resize resamples to the spacing that gives its
//! target shape and, when rounding misses it, fixes the shape with a centred `CropOrPad`.
//! A device chain takes the affines from [`Resample::landed`]. Peak memory: one output image at a
//! time.

use super::super::super::core::dtype::DType;
use super::super::super::core::dtype::{Sample, cast, cast_mut};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::kernels::interp::{self, Pixel};
use super::super::super::sample::array::Array;
use super::super::super::sample::image::Kind;
use super::super::super::sample::itk_grid::affine_of;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::warp::{Target, resample_antialiased, resample_grids};
use super::crop_pad::{CropOrPad, Pad, PadSpec};
use super::planned::landed;
use super::{ItemDesc, Published, Select, Stage, StageCtx, Warning, put};

pub use super::anisotropy::RandomAnisotropy;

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

    /// The shape and affine each image it resamples comes out with.
    pub fn landed(&self, item: &ItemDesc<'_>) -> Result<Vec<(String, [usize; 3], Affine)>> {
        let mut out = Vec::new();
        for i in item.selected(&self.select, false) {
            if self.skip.as_deref() == Some(i.name) || (self.scalars_only && i.kind == Kind::Label)
            {
                continue;
            }
            let of_image;
            let target = match &self.onto {
                Onto::Fixed(t) => t,
                Onto::Image(n) => {
                    let to = item.image(n).ok_or_else(|| missing_target(n))?;
                    of_image = Target::Grid(to.size(), *to.affine);
                    &of_image
                }
            };
            let (_, grid) = resample_grids(i.affine, i.size(), target)?;
            let affine = landed(affine_of(&grid), i.affine);
            out.push((i.name.to_owned(), grid.size, affine));
        }
        Ok(out)
    }
}

impl Stage for Resample {
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        let affines = self.landed(item)?.into_iter().map(|(n, _, a)| (n, a));
        Ok(Published {
            affines: affines.collect(),
            entries: Vec::new(),
        })
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        if self.skip.as_ref().is_some_and(|n| twins.contains(n)) {
            return None;
        }
        self.select.once(twins)
    }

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

impl Resize {
    /// The shape asked of images of shape `si`, and the `Resample` that nears it.
    fn resample(&self, si: [usize; 3], sp: [f64; 3]) -> ([usize; 3], [f64; 3], Resample) {
        let so = [0, 1, 2].map(|a| match self.target[a] {
            -1 => si[a],
            n => n as usize,
        });
        let spacing = [0, 1, 2].map(|a| si[a] as f64 / so[a] as f64 * sp[a]);
        let resample = Resample {
            onto: Onto::Fixed(Target::Spacing(spacing)),
            skip: None,
            image_interp: self.image_interp.clone(),
            label_interp: self.label_interp.clone(),
            scalars_only: false,
            antialias: false,
            select: self.select.clone(),
        };
        (so, spacing, resample)
    }

    /// The centred `CropOrPad` that fixes a resampled shape that misses `so`.
    fn fix(&self, so: [usize; 3]) -> CropOrPad {
        CropOrPad {
            target: so.map(|v| Some(v as f64)),
            units: "voxels".into(),
            only_crop: false,
            only_pad: false,
            random: false,
            pad: Pad {
                bounds: [0; 6],
                mode: PadSpec::Number(0.0),
                select: self.select.clone(),
            },
            fixed: None,
            record: self.record,
        }
    }
}

impl Stage for Resize {
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        let Some(first) = item.0.first() else {
            return Ok(Published::default());
        };
        let (so, _, resample) = self.resample(first.size(), first.spacing());
        let moved = resample.landed(item)?;
        let mut after = item.clone();
        for (i, was) in after.0.iter_mut().zip(&item.0) {
            if let Some((_, [x, y, z], affine)) = moved.iter().find(|m| m.0 == was.name) {
                (i.shape, i.affine) = ([was.shape[0], *x, *y, *z], affine);
            }
        }
        if after.0[0].size() != so {
            return self.fix(so).publish(&after);
        }
        Ok(Published {
            affines: moved.iter().map(|(n, _, a)| (n.clone(), *a)).collect(),
            entries: Vec::new(),
        })
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        self.select.once(twins)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let (so, spacing, resample) = self.resample(s.spatial_shape()?, s.spacing()?);
        resample.apply(s, ctx)?;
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
        self.fix(so).apply(s, ctx)
    }
}
