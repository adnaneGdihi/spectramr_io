//! `Affine` and `ElasticDeformation` (`data/volumes/{affine,elastic}.py`) on every selected image,
//! over `transforms::warp` and `kernels::interp`, in float32 (float64 kept). Each channel's default
//! value is the owner's: a number, the channel `minimum`, or the border `mean`/`otsu`
//! (`pad_value`); the warp's default is the minimum. Their random versions are `warp_random`.
//! Peak memory: one output and one float32 promotion per image at a time.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::{self, Grid, Interp, bspline_field::control_grid};
use super::super::super::kernels::math::{Real, reduce};
use super::super::super::sample::array::Array;
use super::super::super::sample::image::Kind;
use super::super::super::sample::itk_grid::grid_of;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::pad_value::{Source, borders, borders_mean};
use super::super::warp::{AffineParams, affine_map, elastic_coefficients};
use super::intensity::on_work;
use super::planned::affine_option;
use super::{
    Drawn, ImageDesc, ItemDesc, Options, Planned, Published, Select, Stage, StageCtx, Warning,
    is_scalar, put,
};

pub use super::warp_random::{RandomAffine, RandomElastic, coarse_points};

/// A warp samples `image` in its own geometry, a label map with the label interpolation.
fn warp_options(image: &ImageDesc<'_>, label_interp: &str) -> Options {
    let mut own = vec![affine_option(image.affine)];
    if image.kind == Kind::Label {
        own.push(("image_interpolation".into(), Meta::Str(label_interp.into())));
    }
    own
}

#[derive(Clone, Copy, Debug)]
pub enum PadValue {
    Number(f64),
    Minimum,
    Borders { otsu: bool },
}

fn source_of(dt: DType) -> Source {
    match dt {
        DType::F64 => Source::F64,
        DType::F32 | DType::F16 | DType::BF16 => Source::F32,
        _ => Source::Int,
    }
}

/// Each channel of `s` (`n` voxels of `size`) through `run` with its default value.
fn channels<T: Real>(
    s: &[T],
    d: &mut [T],
    size: [usize; 3],
    pad: PadValue,
    src: Source,
    run: impl Fn(&[T], &mut [T], f64) -> Result<()>,
) -> Result<()> {
    let n = size.iter().product::<usize>().max(1);
    for (ch, o) in s.chunks(n).zip(d.chunks_mut(n)) {
        let default = match pad {
            PadValue::Number(v) => v,
            PadValue::Minimum => reduce::min(ch, 1)?.to_f64(),
            PadValue::Borders { otsu } => {
                let flat: Vec<f64> = borders(ch, size).iter().map(|v| v.to_f64()).collect();
                borders_mean(&flat, src, otsu)?
            }
        };
        run(ch, o, default)?;
    }
    Ok(())
}

fn size_of(x: &Array<'_>) -> [usize; 3] {
    let s = x.shape();
    [s[1], s[2], s[3]]
}

pub struct Affine {
    pub params: AffineParams,
    pub image_interp: String,
    pub label_interp: String,
    pub pad_value: PadValue,
    pub pad_label: f64,
    pub check_shape: bool,
    pub select: Select,
}

impl Stage for Affine {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, false)
    }

    fn image_options(&self, image: &ImageDesc<'_>) -> Options {
        let mut own = warp_options(image, &self.label_interp);
        if image.kind == Kind::Label {
            own.push(("default_pad_value".into(), Meta::Float(self.pad_label)));
        }
        own
    }

    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        if self.check_shape {
            item.check_shape()?;
        }
        Ok(Published::default())
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.check_shape {
            s.spatial_shape()?;
        }
        for name in self.select.names(s, false) {
            let image = s.image(&name)?;
            let (interp, pad) = if is_scalar(image) {
                (&self.image_interp, self.pad_value)
            } else {
                (&self.label_interp, PadValue::Number(self.pad_label))
            };
            let (x, a) = (image.data(), image.affine());
            let size = size_of(x);
            let chain = [affine_map(&self.params, a, size)?];
            let (g, c) = (grid_of(a, size), &chain);
            let (it, t, src) = (
                interp::interp_of(interp)?,
                ctx.threads,
                source_of(x.dtype()),
            );
            let (out, ()) = on_work(
                x,
                true,
                |a, b| {
                    channels(a, b, size, pad, src, |s, o, d| {
                        interp::resample_threads(s, &g, o, &g, 1, c, it, d, t)
                    })
                },
                |a, b| {
                    channels(a, b, size, pad, src, |s, o, d| {
                        interp::resample_threads(s, &g, o, &g, 1, c, it, d, t)
                    })
                },
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct Elastic {
    /// `(nx, ny, nz, 3)` control points and their values (float64).
    pub shape: [usize; 4],
    pub points: Vec<f64>,
    pub max_displacement: [f64; 3],
    pub invert: bool,
    pub image_interp: String,
    pub label_interp: String,
    pub select: Select,
}

impl Elastic {
    /// How a device chain runs the warp, fixed or drawn.
    pub fn plan(&self) -> Planned {
        match interp::interp_of(&self.image_interp) {
            Ok(Interp::BSpline) => {
                Planned::Refused("its B-spline image interpolation has no device kernel")
            }
            _ => Planned::Draws,
        }
    }

    /// The calls of a warp with `mesh` control intervals per axis, its points keyed by `seed` or
    /// (`None`) its own options.
    pub fn calls(
        &self,
        item: &ItemDesc<'_>,
        mesh: [usize; 3],
        seed: Option<u64>,
        ctx: &mut StageCtx,
    ) -> Result<Drawn> {
        if self.max_displacement.iter().all(|&v| v == 0.0) {
            return Ok(Drawn::Skip);
        }
        item.check_shape()?;
        let mut calls = Vec::new();
        for i in item.selected(&self.select, false) {
            let control = control_grid(&grid_of(i.affine, i.size()), mesh)?;
            ctx.warnings.extend(self.fold(&control));
            let own = warp_options(&i, &self.label_interp);
            calls.push((i.name.to_owned(), own, seed));
        }
        Ok(Drawn::Images(calls))
    }

    /// The owner's warning when the control grid may fold.
    fn fold(&self, control: &Grid) -> Option<Warning> {
        let folds: Vec<String> = (0..3)
            .filter(|&a| self.max_displacement[a] > control.spacing[a] / 2.0)
            .map(|a| a.to_string())
            .collect();
        (!folds.is_empty()).then(|| Warning {
            message: format!(
                "The maximum displacement is larger than the coarse grid spacing for dimensions: \
                 [{}], so folding may occur. Choose fewer control points or a smaller maximum \
                 displacement",
                folds.join(", ")
            ),
        })
    }

    fn check_points(&self) -> Result<()> {
        let cs = self.shape;
        if cs[3] != 3 || cs[..3].iter().any(|&n| n < 4) {
            return Err(Error::Value(format!(
                "control points {cs:?} must be (nx, ny, nz, 3) with at least 4 per axis"
            )));
        }
        Ok(())
    }
}

impl Stage for Elastic {
    fn planned(&self) -> Planned {
        self.plan()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        self.check_points()?;
        let [x, y, z, _] = self.shape;
        self.calls(item, [x - 3, y - 3, z - 3], None, ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.max_displacement.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        s.spatial_shape()?;
        self.check_points()?;
        let cs = self.shape;
        for name in self.select.names(s, false) {
            let image = s.image(&name)?;
            let interp = if is_scalar(image) {
                &self.image_interp
            } else {
                &self.label_interp
            };
            let (x, size) = (image.data(), size_of(image.data()));
            let coef = elastic_coefficients(&self.points, self.invert, size[2])?;
            let grid = grid_of(image.affine(), size);
            let k = control_grid(&grid, [cs[0] - 3, cs[1] - 3, cs[2] - 3])?;
            let (it, t, src) = (
                interp::interp_of(interp)?,
                ctx.threads,
                source_of(x.dtype()),
            );
            let pad = PadValue::Minimum;
            let (g, kf, cf) = (&grid, &k, &coef[..]);
            let (out, ()) = on_work(
                x,
                true,
                |a, b| {
                    channels(a, b, size, pad, src, |s, o, d| {
                        interp::warp_bspline_threads(s, g, o, 1, kf, cf, it, d, t)
                    })
                },
                |a, b| {
                    channels(a, b, size, pad, src, |s, o, d| {
                        interp::warp_bspline_threads(s, g, o, 1, kf, cf, it, d, t)
                    })
                },
            )?;
            ctx.warnings.extend(self.fold(&k));
            put(s, &name, out)?;
        }
        Ok(())
    }
}
