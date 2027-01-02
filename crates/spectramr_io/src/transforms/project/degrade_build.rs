//! `Degrade`'s options: one reader for the constructor's check and for the stage, so what the
//! shell accepts is what runs. Names are held against the live tables (`degrade::served`); the
//! values of an axis's own options are its kernel's to check. Peak memory: the array inputs.

use super::super::super::core::meta::Meta;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::degrade::inputs::{Input, Values};
use super::super::super::degrade::served::{Acq, Served, modes, served};
use super::super::super::degrade::volume::geometry::{Fields, Geometry};
use super::super::super::degrade::{self, Source};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, number_of, numbers_of};
use super::super::super::sample::layout::PeAxis;
use super::super::stage::{SELECT_OPTIONS, Select, StageSpec, select_of};
use super::checks::{OptionCheck, owned, repr, value};
use super::degrade::{Degrade, TAG, Theta};
use super::degrade_layout::input_of;
use super::degrade_spec::{opts_of, truthy};

type Refused<T> = Result<T, Refusal>;

/// The fields of an acquisition geometry, as `degrade_volume_into` and `Degrade` take them.
pub const GEOMETRY_FIELDS: [&str; 7] = [
    "mode",
    "voxel_mm",
    "slice_thickness_mm",
    "slice_gap_mm",
    "slice_order",
    "line_order",
    "b0_axis",
];

fn type_error(text: String) -> Refusal {
    Refusal::owner(Class::Type, text)
}

/// `geometry` with `acq`'s mode; a slice has none.
fn geometry_of(a: &Args<'_>, acq: Acq) -> Refused<Fields> {
    let given = match a.value("geometry")? {
        Meta::Map(kv) => kv,
        _ => return Err(a.wrong_value("geometry")),
    };
    let Acq::Volume(mode) = acq else {
        return match given.first() {
            None => Ok(Fields::default()),
            Some((k, _)) => Err(value(format!(
                "{TAG}: geometry ({k}) describes a stack or a volume; mode \"slice\" takes none. \
                 Use mode \"multislice_2d\" or \"volume_3d\""
            ))),
        };
    };
    let mut f = Fields {
        mode: Some(mode.name().into()),
        ..Fields::default()
    };
    for (k, v) in given.iter().filter(|(_, v)| *v != Meta::None) {
        let bad = || type_error(format!("{TAG}: geometry {k:?} cannot be {}", repr(v)));
        let number = || number_of(v).map(Some).ok_or_else(bad);
        let text = || match v {
            Meta::Str(s) => Ok(Some(s.clone())),
            _ => Err(bad()),
        };
        match k.as_str() {
            "voxel_mm" => f.voxel_mm = Some(numbers_of(v).ok_or_else(bad)?),
            "slice_thickness_mm" => f.slice_thickness_mm = number()?,
            "slice_gap_mm" => f.slice_gap_mm = number()?,
            "slice_order" => f.slice_order = text()?,
            "line_order" => f.line_order = text()?,
            "b0_axis" => f.b0_axis = text()?,
            "mode" => {
                return Err(value(format!(
                    "{TAG}: give the mode as mode=..., not in geometry"
                )));
            }
            _ => {
                return Err(type_error(format!(
                    "{TAG}: geometry has no field {k:?}; fields: {:?}",
                    &GEOMETRY_FIELDS[1..]
                )));
            }
        }
    }
    // Checked now with a stand-in voxel size when the image's affine will give it.
    Geometry::from_fields(&Fields {
        voxel_mm: f.voxel_mm.clone().or(Some(vec![f64::MAX; 3])),
        ..f.clone()
    })
    .map_err(Refusal::of_error)?;
    Ok(f)
}

/// The table's row of the axis, or why there is none.
fn row_of(source: Source, axis: &str, acq: Acq) -> Refused<Served> {
    if let Some(row) = served(source, axis, acq) {
        return Ok(row);
    }
    let name = degrade::check_name(source, axis);
    let serving = modes(source, axis);
    match name {
        // An unknown name, or one no mode serves, keeps the table's own words.
        Err(e) if serving.is_empty() => Err(Refusal::of_error(e)),
        _ => Err(value(format!(
            "{TAG}: {} axis {axis:?} does not run in mode {:?}; it runs in {serving:?}",
            source.label(),
            acq.name()
        ))),
    }
}

/// The input names of the option `k`, each one the axis reads.
fn names_of(a: &Args<'_>, k: &'static str, axis: &str, row: &Served) -> Refused<Vec<String>> {
    let names = a.texts(k)?;
    match names.iter().find(|n| !row.inputs.contains(n)) {
        Some(n) => Err(type_error(format!(
            "{TAG}: {axis:?} reads no input {n:?}; it reads {:?}",
            row.inputs
        ))),
        None => Ok(names.into_iter().map(str::to_owned).collect()),
    }
}

/// `theta` once or per image in `[0, 1]`, or a `(lo, hi)` range there.
fn theta_of(a: &Args<'_>) -> Refused<Theta> {
    let bad = |v: &Meta| {
        value(format!(
            "{TAG}: theta must be a number or a (lo, hi) range in [0, 1]; got {}",
            repr(v)
        ))
    };
    let v = a.value("theta")?;
    if let Meta::List(_) | Meta::Tuple(_) = v {
        let (lo, hi) = a.range("theta")?;
        return if 0.0 <= lo && lo <= hi && hi <= 1.0 {
            Ok(Theta::Range(lo, hi))
        } else {
            Err(bad(v))
        };
    }
    let inside = |m: &Meta| number_of(m).filter(|t| (0.0..=1.0).contains(t));
    let held = match v {
        Meta::Map(m) => m.iter().all(|(_, x)| inside(x).is_some()),
        x => inside(x).is_some(),
    };
    if !held {
        return Err(bad(v));
    }
    Ok(Theta::Given(a.per_image("theta", Ty::Number, number_of)?))
}

/// Everything but the input arrays, which a constructor check does not carry.
fn read(a: &Args<'_>) -> Refused<(Degrade, Vec<String>)> {
    let source = Source::parse(a.text("source")?).map_err(Refusal::of_error)?;
    let axis = a.text("axis")?.to_owned();
    let acq = Acq::parse(a.text("mode")?).map_err(owned)?;
    let row = row_of(source, &axis, acq)?;
    let pe = PeAxis::from_int(a.int("phase_encode_axis")?).map_err(owned)?;
    let theta = theta_of(a)?;
    let seed = match a.value("seed")? {
        Meta::None => None,
        _ => Some(a.per_image("seed", Ty::Int, |v| match v {
            Meta::Int(i) => Some(*i),
            _ => None,
        })?),
    };
    if seed.is_some() && matches!(theta, Theta::Range(..)) {
        return Err(value(format!(
            "{TAG}: a theta range is drawn per sample, so it takes no seed; give one theta"
        )));
    }
    let options = opts_of(a, "axis_kwargs")?;
    if let Some((k, _)) = options
        .iter()
        .find(|(k, _)| !row.options.contains(&k.as_str()))
    {
        return Err(type_error(format!(
            "{TAG}: {axis:?} takes no option {k:?}; it takes {:?}",
            row.options
        )));
    }
    let select = select_of(a)?;
    let images = images_of(a, &axis, &row, &select)?;
    let absent = names_of(a, "absent", &axis, &row)?;
    let arrays = names_of(a, "input_names", &axis, &row)?;
    let stated = |n: &str| arrays.iter().any(|x| x == n) || images.iter().any(|(x, _)| x == n);
    if row.requires.contains(&"qmaps") && !row.inputs.iter().any(|n| stated(n)) {
        return Err(value(format!(
            "{TAG}: {axis:?} requires input qmaps but none was given; name its images in \
             inputs={{\"qmaps\": {{...}}}}"
        )));
    }
    let given = absent.into_iter().map(|name| Input {
        name,
        shape: vec![],
        values: Values::None,
    });
    let stage = Degrade {
        geometry: geometry_of(a, acq)?,
        source,
        axis,
        acq,
        theta,
        seed,
        pe_w: pe == PeAxis::W,
        options,
        given: given.collect(),
        images,
        image_arrays: None,
        served: row,
        record: truthy(a.value("record")?),
        select,
    };
    Ok((stage, arrays))
}

/// `{input: image}`, each input one the axis reads and no image one the stage was told to degrade.
fn images_of(
    a: &Args<'_>,
    axis: &str,
    row: &Served,
    select: &Select,
) -> Refused<Vec<(String, String)>> {
    let Meta::Map(kv) = a.value("images")? else {
        return Err(a.wrong_value("images"));
    };
    let mut out = Vec::with_capacity(kv.len());
    for (input, image) in kv {
        let Meta::Str(image) = image else {
            return Err(a.wrong_value("images"));
        };
        if !row.inputs.contains(&input.as_str()) {
            return Err(type_error(format!(
                "{TAG}: {axis:?} reads no input {input:?}; it reads {:?}",
                row.inputs
            )));
        }
        if select.include.as_ref().is_some_and(|i| i.contains(image)) {
            return Err(value(format!(
                "{TAG}: image {image:?} is the input {input}, so it cannot also be degraded; \
                 take it out of include"
            )));
        }
        out.push((input.clone(), image.clone()));
    }
    Ok(out)
}

impl StageSpec for Degrade {
    const SPEC: Spec = Spec {
        name: TAG,
        options: &[
            Opt::required("source", Ty::Text),
            Opt::required("axis", Ty::Text),
            Opt::required("theta", Ty::Any),
            Opt::required("seed", Ty::Any),
            Opt::required("phase_encode_axis", Ty::Int),
            Opt::required("mode", Ty::Text),
            Opt::required("geometry", Ty::Any),
            Opt::required("axis_kwargs", Ty::Any),
            Opt::required("images", Ty::Any),
            Opt::required("absent", Ty::Texts),
            Opt::required("input_names", Ty::Texts),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
            Opt::optional("input_arrays", Ty::ArrayList),
            Opt::optional("image_arrays", Ty::ArrayList),
        ],
    };

    fn build(a: &Args<'_>) -> Refused<Self> {
        let (mut stage, names) = read(a)?;
        let arrays = a.array_list("input_arrays")?.unwrap_or_default();
        if names.len() != arrays.len() {
            return Err(a.wrong_value("input_names"));
        }
        for (name, x) in names.iter().zip(arrays) {
            stage
                .given
                .push(input_of(name, x).map_err(Refusal::of_error)?);
        }
        stage.image_arrays = a.array_list("image_arrays")?.map(<[_]>::to_vec);
        Ok(stage)
    }
}

/// The constructor's check: the same reader, before any array is at hand.
pub struct DegradeCheck;

impl OptionCheck for DegradeCheck {
    const SPEC: Spec = <Degrade as StageSpec>::SPEC;

    fn run(a: &Args<'_>) -> Refused<()> {
        read(a).map(drop)
    }
}
