//! `Affine`, `ElasticDeformation` and their random versions (`data/volumes/{affine,elastic}.py`)
//! on every selected image, over `transforms::warp` and `kernels::interp`, in float32 (float64
//! kept). Each channel's default value is the owner's: a number, the channel `minimum`, or the
//! border `mean`/`otsu` (`pad_value`); the warp's default is the minimum. `RandomAffine` draws
//! `"RandomAffine.{scales,degrees,translation}"` (three uniforms each, inside its six-number
//! ranges); `RandomElasticDeformation` draws its float32 coarse field from one stream. Both record
//! their twins. Peak memory: one output and one float32 promotion per image at a time.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::{self, bspline_field::control_grid};
use super::super::super::kernels::math::{Real, reduce};
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::itk_grid::grid_of;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::pad_value::{Source, borders, borders_mean};
use super::super::warp::{AffineParams, affine_map, coarse_field, elastic_coefficients};
use super::intensity::on_work;
use super::{Planned, Select, Stage, StageCtx, Warning, is_scalar, put};

/// Why a device chain does not run the warps yet.
const AFFINE_ITEMS: &str = "its device call takes each image's affine and label interpolation, \
                            which the chain does not pass";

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
        Planned::Refused(AFFINE_ITEMS)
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

pub struct RandomAffine {
    pub scales: [f64; 6],
    pub degrees: [f64; 6],
    pub translation: [f64; 6],
    pub isotropic: bool,
    /// The twin's fixed arguments (centre, interpolation, pad rules, `check_shape`).
    pub twin: Affine,
    pub record: bool,
}

fn sextet(ctx: &mut StageCtx, op: &str, r: &[f64; 6]) -> Result<[f64; 3]> {
    let u = ctx.uniform(op, 3, 0.0, 1.0)?;
    Ok([0, 1, 2].map(|a| r[2 * a] + (r[2 * a + 1] - r[2 * a]) * u[a]))
}

impl Stage for RandomAffine {
    fn planned(&self) -> Planned {
        Planned::Refused(AFFINE_ITEMS)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let mut scales = sextet(ctx, "RandomAffine.scales", &self.scales)?;
        if self.isotropic {
            scales = [scales[0]; 3];
        }
        let degrees = sextet(ctx, "RandomAffine.degrees", &self.degrees)?;
        let translation = sextet(ctx, "RandomAffine.translation", &self.translation)?;
        let t = &self.twin;
        let params = AffineParams {
            scales,
            degrees,
            translation,
            ..t.params
        };
        let twin = Affine {
            params,
            image_interp: t.image_interp.clone(),
            label_interp: t.label_interp.clone(),
            pad_value: t.pad_value,
            pad_label: t.pad_label,
            check_shape: t.check_shape,
            select: t.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let tuple = |v: [f64; 3]| Meta::Tuple(v.iter().map(|&x| Meta::Float(x)).collect());
            let p = vec![
                ("scales".into(), tuple(scales)),
                ("degrees".into(), tuple(degrees)),
                ("translation".into(), tuple(translation)),
            ];
            s.add_stage("Affine", p);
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

impl Stage for Elastic {
    fn planned(&self) -> Planned {
        Planned::Refused(AFFINE_ITEMS)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.max_displacement.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        s.spatial_shape()?;
        let cs = self.shape;
        if cs[3] != 3 || cs[..3].iter().any(|&n| n < 4) {
            return Err(Error::Value(format!(
                "control points {cs:?} must be (nx, ny, nz, 3) with at least 4 per axis"
            )));
        }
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
            let folds: Vec<String> = (0..3)
                .filter(|&a| self.max_displacement[a] > k.spacing[a] / 2.0)
                .map(|a| a.to_string())
                .collect();
            if !folds.is_empty() {
                ctx.warnings.push(Warning {
                    message: format!(
                        "The maximum displacement is larger than the coarse grid spacing for \
                         dimensions: [{}], so folding may occur. Choose fewer control points or \
                         a smaller maximum displacement",
                        folds.join(", ")
                    ),
                });
            }
            put(s, &name, out)?;
        }
        Ok(())
    }
}

/// `RandomElasticDeformation.get_params`'s float32 coarse field `(nx, ny, nz, 3)` (flat): the
/// stream's uniforms through the owner's `(u - 0.5) * 2 * max`, the locked borders zeroed.
pub fn coarse_points(
    stream: &Stream,
    control: [usize; 3],
    max: [f64; 3],
    locked: usize,
) -> Result<Vec<f32>> {
    let mut u = vec![0f32; control.iter().product::<usize>() * 3];
    stream.fill_uniform_f32(0, &mut u)?;
    coarse_field(&mut u, control, max, locked)?;
    Ok(u)
}

pub struct RandomElastic {
    pub control: [usize; 3],
    pub locked: usize,
    /// The twin's fixed arguments; its points are drawn.
    pub twin: Elastic,
    pub record: bool,
}

impl Stage for RandomElastic {
    fn planned(&self) -> Planned {
        Planned::Refused(AFFINE_ITEMS)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        s.spatial_shape()?;
        let c = self.control;
        let t = &self.twin;
        let stream = ctx.stream("RandomElasticDeformation")?;
        let u = coarse_points(&stream, c, t.max_displacement, self.locked)?;
        let twin = Elastic {
            shape: [c[0], c[1], c[2], 3],
            points: u.iter().map(|&v| v as f64).collect(),
            max_displacement: t.max_displacement,
            invert: false,
            image_interp: t.image_interp.clone(),
            label_interp: t.label_interp.clone(),
            select: t.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let values = twin.points;
            let cp = Meta::Floats {
                shape: vec![c[0], c[1], c[2], 3],
                values,
                f32: true,
            };
            s.add_stage("ElasticDeformation", vec![("control_points".into(), cp)]);
        }
        Ok(())
    }
}
