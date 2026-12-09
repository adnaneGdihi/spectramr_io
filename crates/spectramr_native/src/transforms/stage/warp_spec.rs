//! `Affine`, `RandomAffine`, `ElasticDeformation` and `RandomElasticDeformation` built from
//! their shells' options.
//! Peak memory: the options (the control points are copied once per build).

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Meta;
use super::super::warp::AffineParams;
use super::warp::{Affine, Elastic, PadValue, RandomAffine, RandomElastic};
use super::{SELECT_OPTIONS, StageSpec, select_of};

/// The options every warp reads for its interpolators.
const INTERP: [Opt; 2] = [
    Opt::required("image_interpolation", Ty::Text),
    Opt::required("label_interpolation", Ty::Text),
];

fn triple(a: &Args<'_>, k: &'static str) -> Result<[f64; 3], Refusal> {
    a.numbers(k)?.try_into().map_err(|_| a.wrong_value(k))
}

fn pad_value(a: &Args<'_>) -> Result<PadValue, Refusal> {
    Ok(match a.value("default_pad_value")? {
        Meta::Str(s) if s == "minimum" => PadValue::Minimum,
        Meta::Str(s) if s == "otsu" => PadValue::Borders { otsu: true },
        Meta::Str(_) => PadValue::Borders { otsu: false },
        _ => PadValue::Number(a.number("default_pad_value")?),
    })
}

fn affine_stage(a: &Args<'_>, params: AffineParams) -> Result<Affine, Refusal> {
    Ok(Affine {
        params,
        image_interp: a.text("image_interpolation")?.to_owned(),
        label_interp: a.text("label_interpolation")?.to_owned(),
        pad_value: pad_value(a)?,
        pad_label: a.number("default_pad_label")?,
        check_shape: a.flag("check_shape")?,
        select: select_of(a)?,
    })
}

macro_rules! warp_options {
    ($( $own:expr ),* $(,)?) => {
        &[
            $( $own, )*
            INTERP[0],
            INTERP[1],
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ]
    };
}

impl StageSpec for Affine {
    const SPEC: Spec = Spec {
        name: "Affine",
        options: warp_options![
            Opt::required("scales", Ty::Any),
            Opt::required("degrees", Ty::Any),
            Opt::required("translation", Ty::Any),
            Opt::required("use_image_center", Ty::Bool),
            Opt::required("invert_transform", Ty::Bool),
            Opt::required("default_pad_value", Ty::Any),
            Opt::required("default_pad_label", Ty::Number),
            Opt::required("check_shape", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let params = AffineParams {
            scales: triple(a, "scales")?,
            degrees: triple(a, "degrees")?,
            translation: triple(a, "translation")?,
            image_centre: a.flag("use_image_center")?,
            invert: a.flag("invert_transform")?,
        };
        affine_stage(a, params)
    }
}

impl StageSpec for RandomAffine {
    const SPEC: Spec = Spec {
        name: "RandomAffine",
        options: warp_options![
            Opt::required("scales", Ty::Any),
            Opt::required("degrees", Ty::Any),
            Opt::required("translation", Ty::Any),
            Opt::required("isotropic", Ty::Bool),
            Opt::required("center", Ty::Text),
            Opt::required("default_pad_value", Ty::Any),
            Opt::required("default_pad_label", Ty::Number),
            Opt::required("check_shape", Ty::Bool),
            Opt::required("record", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let params = AffineParams {
            scales: [1.0; 3],
            degrees: [0.0; 3],
            translation: [0.0; 3],
            image_centre: a.text("center")? == "image",
            invert: false,
        };
        Ok(RandomAffine {
            scales: a.six("scales")?,
            degrees: a.six("degrees")?,
            translation: a.six("translation")?,
            isotropic: a.flag("isotropic")?,
            twin: affine_stage(a, params)?,
            record: a.flag("record")?,
        })
    }
}

fn elastic(
    a: &Args<'_>,
    shape: [usize; 4],
    points: Vec<f64>,
    invert: bool,
) -> Result<Elastic, Refusal> {
    Ok(Elastic {
        shape,
        points,
        max_displacement: triple(a, "max_displacement")?,
        invert,
        image_interp: a.text("image_interpolation")?.to_owned(),
        label_interp: a.text("label_interpolation")?.to_owned(),
        select: select_of(a)?,
    })
}

impl StageSpec for Elastic {
    const SPEC: Spec = Spec {
        name: "ElasticDeformation",
        options: warp_options![
            Opt::required("control_points", Ty::Any),
            Opt::required("max_displacement", Ty::Any),
            Opt::required("invert_transform", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let Meta::Floats { shape, values, .. } = a.value("control_points")? else {
            return Err(a.wrong_value("control_points"));
        };
        let Ok(shape) = <[usize; 4]>::try_from(shape.as_slice()) else {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "control points {shape:?} must be (nx, ny, nz, 3) with at least 4 per axis"
                ),
            ));
        };
        elastic(a, shape, values.clone(), a.flag("invert_transform")?)
    }
}

impl StageSpec for RandomElastic {
    const SPEC: Spec = Spec {
        name: "RandomElasticDeformation",
        options: warp_options![
            Opt::required("num_control_points", Ty::Ints),
            Opt::required("max_displacement", Ty::Any),
            Opt::required("num_locked_borders", Ty::Int),
            Opt::required("record", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let control = a
            .ints("num_control_points")?
            .into_iter()
            .map(|i| usize::try_from(i).map_err(|_| a.wrong_value("num_control_points")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RandomElastic {
            control: control
                .try_into()
                .map_err(|_| a.wrong_value("num_control_points"))?,
            locked: usize::try_from(a.int("num_locked_borders")?)
                .map_err(|_| a.wrong_value("num_locked_borders"))?,
            twin: elastic(a, [0; 4], Vec::new(), false)?,
            record: a.flag("record")?,
        })
    }
}

#[cfg(test)]
#[path = "warp_spec_tests.rs"]
mod tests;
