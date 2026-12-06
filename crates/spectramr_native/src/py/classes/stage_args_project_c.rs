//! Project augmentation stages (family 6) past `stage_args_project_b`, by class name.
//! Peak memory: the stage arguments.

use super::super::super::transforms::project::intensity_aug::{
    Fields, Kind, RicianNoise, ScaleAug,
};
use super::super::super::transforms::project::marker::SyntheticMarker;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::stages::{Plan, over, select};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Per-image normal fields `[(n_r, n_i), ...]` given as tensors.
fn fields(v: Option<Bound<'_, PyAny>>) -> PyResult<Option<Fields>> {
    v.map(|list| {
        list.try_iter()?
            .map(|pair| {
                let (a, b): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair?.extract()?;
                let flat = |t: Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
                    t.call_method0("flatten")?.call_method0("tolist")?.extract()
                };
                Ok((flat(a)?, flat(b)?))
            })
            .collect()
    })
    .transpose()
}

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::RandomBrightness | K::RandomContrast => {
            let (k, attr) = if sk == K::RandomBrightness {
                (Kind::Brightness, "brightness_range")
            } else {
                (Kind::Contrast, "contrast_range")
            };
            Box::new(ScaleAug {
                kind: k,
                range: op.getattr(attr)?.extract()?,
                select: select(op)?,
                given: over(o, "factors")?.map(|v| v.extract()).transpose()?,
            })
        }
        K::RandomRicianNoise => Box::new(RicianNoise {
            sigma: op.getattr("noise_level")?.extract()?,
            select: select(op)?,
            given: fields(over(o, "fields")?)?,
        }),
        K::SyntheticMarkerTransform => Box::new(SyntheticMarker {
            num_markers: op.getattr("num_markers")?.extract()?,
            sigma_px: op.getattr("sigma_px")?.extract()?,
            amplitude: op.getattr("amplitude")?.extract()?,
            seed: op.getattr("seed")?.extract()?,
            run_seed: op.getattr("run_seed")?.extract()?,
            given: over(o, "centres")?
                .map(|v| v.call_method0("flatten")?.call_method0("tolist")?.extract())
                .transpose()?,
        }),
        _ => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {kind:?}"
            )));
        }
    })
}
