//! The spatial half of the stage registry (`stage_args`): flips, crops and pads, resampling and
//! the warps. A mask-centred `CropOrPad`, a `Resample` onto a file, an `Image` object or with a
//! `pre_affine_name` take their placement or target from Python (`overrides`).
//! Peak memory: the stage arguments (mask tensors are borrowed, not copied).

use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage::crop_pad::{Crop, CropOrPad, Pad, Six};
use super::super::super::transforms::stage::flip::{Flip, RandomFlip};
use super::super::super::transforms::stage::resample::{Onto, RandomAnisotropy, Resample, Resize};
use super::super::super::transforms::stage::warp::{
    Affine as AffineStage, Elastic, PadValue, RandomAffine, RandomElastic,
};
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::super::transforms::warp::{AffineParams, Target};
use super::super::plane::pad_spec;
use super::image::affine_of;
use super::stage_args::int;
use super::stages::{Plan, arg, over, select};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

/// Integer axes, or None when one is named by orientation.
fn axes(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<usize>>> {
    let mut out = Vec::new();
    for a in v.try_iter()? {
        match a?.extract::<usize>() {
            Ok(i) => out.push(i),
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(out))
}

fn six_of(v: &Bound<'_, PyAny>) -> PyResult<Option<Six>> {
    v.extract()
}

fn triple(v: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let np = v.py().import("numpy")?;
    let a = np
        .call_method1("asarray", (v, np.getattr("float64")?))?
        .call_method1("reshape", (3,))?;
    a.call_method0("tolist")?.extract()
}

/// `("spacing", (sx, sy, sz))` or `("grid", (shape, affine))`, as `Resample._resolve_target`.
fn target(t: &Bound<'_, PyAny>) -> PyResult<Target> {
    let (kind, value): (String, Bound<'_, PyAny>) = t.extract()?;
    if kind == "spacing" {
        return Ok(Target::Spacing(triple(&value)?));
    }
    let (shape, affine): (Bound<'_, PyAny>, Bound<'_, PyAny>) = value.extract()?;
    Ok(Target::Grid(shape.extract()?, affine_of(&affine)?))
}

fn interp(op: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    op.getattr(name)?.extract()
}

fn pad_value(v: &Bound<'_, PyAny>) -> PyResult<PadValue> {
    if v.is_instance_of::<PyString>() {
        return Ok(match v.extract::<String>()?.as_str() {
            "minimum" => PadValue::Minimum,
            "otsu" => PadValue::Borders { otsu: true },
            _ => PadValue::Borders { otsu: false },
        });
    }
    Ok(PadValue::Number(v.extract()?))
}

fn affine_stage(op: &Bound<'_, PyAny>, params: AffineParams) -> PyResult<AffineStage> {
    Ok(AffineStage {
        params,
        image_interp: interp(op, "image_interpolation")?,
        label_interp: interp(op, "label_interpolation")?,
        pad_value: pad_value(&op.getattr("default_pad_value")?)?,
        pad_label: op.getattr("default_pad_label")?.extract()?,
        check_shape: op.getattr("check_shape")?.is_truthy()?,
        select: select(op)?,
    })
}

fn elastic(
    op: &Bound<'_, PyAny>,
    shape: [usize; 4],
    points: Vec<f64>,
    invert: bool,
) -> PyResult<Elastic> {
    Ok(Elastic {
        shape,
        points,
        max_displacement: triple(&op.getattr("max_displacement")?)?,
        invert,
        image_interp: interp(op, "image_interpolation")?,
        label_interp: interp(op, "label_interpolation")?,
        select: select(op)?,
    })
}

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
    record: bool,
) -> PyResult<Option<Box<dyn Stage>>> {
    let s: Box<dyn Stage> = match sk {
        K::Flip | K::RandomFlip => {
            let Some(axes) = axes(&arg(op, o, "axes")?)? else {
                return Ok(None);
            };
            if sk == K::Flip {
                Box::new(Flip {
                    axes,
                    select: select(op)?,
                })
            } else {
                let flip_probability = op.getattr("flip_probability")?.extract()?;
                Box::new(RandomFlip {
                    axes,
                    flip_probability,
                    select: select(op)?,
                    record,
                })
            }
        }
        K::Crop => Box::new(Crop {
            bounds: op.getattr("bounds_parameters")?.extract()?,
            select: select(op)?,
        }),
        K::Pad => Box::new(Pad {
            bounds: op.getattr("bounds_parameters")?.extract()?,
            mode: pad_spec(&op.getattr("padding_mode")?)?,
            select: select(op)?,
        }),
        K::CropOrPad => {
            let fixed = match over(o, "plan")? {
                Some(p) => {
                    let (a, b): (Bound<'_, PyAny>, Bound<'_, PyAny>) = p.extract()?;
                    Some((six_of(&a)?, six_of(&b)?))
                }
                None if !op.getattr("mask_name")?.is_none() => return Ok(None),
                None => None,
            };
            let target: Option<Vec<Option<f64>>> = op.call_method0("_target")?.extract()?;
            let target = target.map_or([None; 3], |t| [t[0], t[1], t[2]]);
            let pad = Pad {
                bounds: [0; 6],
                mode: pad_spec(&op.getattr("padding_mode")?)?,
                select: select(op)?,
            };
            Box::new(CropOrPad {
                target,
                units: op.getattr("units")?.extract()?,
                only_crop: op.getattr("only_crop")?.is_truthy()?,
                only_pad: op.getattr("only_pad")?.is_truthy()?,
                random: op.getattr("location")?.extract::<String>()? == "random",
                pad,
                fixed,
                record,
            })
        }
        K::Resample => {
            let t = op.getattr("target")?;
            let (onto, skip) = match over(o, "target")? {
                Some(v) => (
                    Onto::Fixed(target(&v)?),
                    over(o, "skip")?.map(|n| n.extract()).transpose()?,
                ),
                None if !op.getattr("pre_affine_name")?.is_none() => return Ok(None),
                None if t.is_instance_of::<PyString>() => {
                    let path = op.py().import("pathlib")?.getattr("Path")?.call1((&t,))?;
                    if path.call_method0("is_file")?.is_truthy()? {
                        return Ok(None);
                    }
                    let n: String = t.extract()?;
                    (Onto::Image(n.clone()), Some(n))
                }
                None if t.is_instance(
                    &op.py()
                        .import("spectramr.data.plane.image")?
                        .getattr("Image")?,
                )? =>
                {
                    return Ok(None);
                }
                None if t.is_instance(&op.py().import("pathlib")?.getattr("Path")?)? => {
                    return Ok(None);
                }
                None => (
                    Onto::Fixed(target(
                        &op.call_method1("_resolve_target", (&t, op.py().None()))?,
                    )?),
                    None,
                ),
            };
            Box::new(Resample {
                onto,
                skip,
                image_interp: interp(op, "image_interpolation")?,
                label_interp: interp(op, "label_interpolation")?,
                scalars_only: op.getattr("scalars_only")?.is_truthy()?,
                antialias: op.getattr("antialias")?.is_truthy()?,
                select: select(op)?,
            })
        }
        K::Resize => {
            let t: Vec<i64> = op
                .getattr("target_shape")?
                .call_method0("tolist")?
                .extract()?;
            Box::new(Resize {
                target: [t[0], t[1], t[2]],
                image_interp: interp(op, "image_interpolation")?,
                label_interp: interp(op, "label_interpolation")?,
                select: select(op)?,
                record,
            })
        }
        K::RandomAnisotropy => Box::new(RandomAnisotropy {
            axes: op
                .getattr("axes")?
                .try_iter()?
                .map(|a| Ok(int(&a?)? as usize))
                .collect::<PyResult<_>>()?,
            range: op.getattr("downsampling_range")?.extract()?,
            image_interp: interp(op, "image_interpolation")?,
            scalars_only: op.getattr("scalars_only")?.is_truthy()?,
            select: select(op)?,
            record,
        }),
        K::Affine => {
            let params = AffineParams {
                scales: triple(&op.getattr("scales")?)?,
                degrees: triple(&op.getattr("degrees")?)?,
                translation: triple(&op.getattr("translation")?)?,
                image_centre: op.getattr("use_image_center")?.is_truthy()?,
                invert: op.getattr("invert_transform")?.is_truthy()?,
            };
            Box::new(affine_stage(op, params)?)
        }
        K::RandomAffine => {
            let image_centre = op.getattr("center")?.extract::<String>()? == "image";
            let params = AffineParams {
                scales: [1.0; 3],
                degrees: [0.0; 3],
                translation: [0.0; 3],
                image_centre,
                invert: false,
            };
            Box::new(RandomAffine {
                scales: op.getattr("scales")?.extract()?,
                degrees: op.getattr("degrees")?.extract()?,
                translation: op.getattr("translation")?.extract()?,
                isotropic: op.getattr("isotropic")?.is_truthy()?,
                twin: affine_stage(op, params)?,
                record,
            })
        }
        K::ElasticDeformation => {
            let np = op.py().import("numpy")?;
            let cp = np.call_method1(
                "ascontiguousarray",
                (op.getattr("control_points")?, np.getattr("float64")?),
            )?;
            let shape: Vec<usize> = cp.getattr("shape")?.extract()?;
            let Ok(shape) = <[usize; 4]>::try_from(shape.as_slice()) else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "control points {shape:?} must be (nx, ny, nz, 3) with at least 4 per axis"
                )));
            };
            let points = cp
                .call_method0("ravel")?
                .call_method0("tolist")?
                .extract()?;
            Box::new(elastic(
                op,
                shape,
                points,
                op.getattr("invert_transform")?.is_truthy()?,
            )?)
        }
        K::RandomElasticDeformation => Box::new(RandomElastic {
            control: op.getattr("num_control_points")?.extract()?,
            locked: op.getattr("num_locked_borders")?.extract()?,
            twin: elastic(op, [0; 4], Vec::new(), false)?,
            record,
        }),
        _ => return super::stage_args_project::stage(kind, sk, op, o, _plan).map(Some),
    };
    Ok(Some(s))
}
