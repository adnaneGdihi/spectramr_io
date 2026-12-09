//! The spatial half of the stage registry (`stage_args`): flips, crops and pads, resampling and
//! the warps. A mask-centred `CropOrPad`, a `Resample` onto a file, an `Image` object or with a
//! `pre_affine_name` take their placement or target from Python (`overrides`).
//! Peak memory: the stage arguments (mask tensors are borrowed, not copied).

use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage::resample::{Onto, Resample};
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::super::transforms::warp::Target;
use super::image::affine_of;
use super::stages::{Plan, over, select};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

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

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Option<Box<dyn Stage>>> {
    let s: Box<dyn Stage> = match sk {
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
        _ => return super::stage_args_project::stage(kind, sk, op, o, _plan).map(Some),
    };
    Ok(Some(s))
}
