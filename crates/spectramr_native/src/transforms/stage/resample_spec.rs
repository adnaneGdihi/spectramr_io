//! `Resize` and `RandomAnisotropy` built from their shells' options.
//! Peak memory: the options.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, numbers_of};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::warp::Target;
use super::resample::{Onto, RandomAnisotropy, Resample, Resize};
use super::{SELECT_OPTIONS, StageSpec, select_of};

impl StageSpec for Resize {
    const SPEC: Spec = Spec {
        name: "Resize",
        options: &[
            Opt::required("target_shape", Ty::Ints),
            Opt::required("image_interpolation", Ty::Text),
            Opt::required("label_interpolation", Ty::Text),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let [x, y, z] = a.ints("target_shape")?[..] else {
            return Err(a.wrong_value("target_shape"));
        };
        Ok(Resize {
            target: [x, y, z],
            image_interp: a.text("image_interpolation")?.to_owned(),
            label_interp: a.text("label_interpolation")?.to_owned(),
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for RandomAnisotropy {
    const SPEC: Spec = Spec {
        name: "RandomAnisotropy",
        options: &[
            Opt::required("axes", Ty::Ints),
            Opt::required("downsampling_range", Ty::Any),
            Opt::required("image_interpolation", Ty::Text),
            Opt::required("scalars_only", Ty::Bool),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let axes = a
            .ints("axes")?
            .into_iter()
            .map(|i| usize::try_from(i).map_err(|_| a.wrong_value("axes")))
            .collect::<Result<_, _>>()?;
        Ok(RandomAnisotropy {
            axes,
            range: a.range("downsampling_range")?,
            image_interp: a.text("image_interpolation")?.to_owned(),
            scalars_only: a.flag("scalars_only")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

fn grid_of(a: &Args<'_>, v: &Meta) -> Result<Target, Refusal> {
    let (Meta::List(l) | Meta::Tuple(l)) = v else {
        return Err(a.wrong_value("target"));
    };
    let [
        shape,
        Meta::Floats {
            shape: dims,
            values,
            ..
        },
    ] = &l[..]
    else {
        return Err(a.wrong_value("target"));
    };
    let shape = match shape {
        Meta::List(s) | Meta::Tuple(s) => s
            .iter()
            .map(|m| match m {
                Meta::Int(i) => usize::try_from(*i).ok(),
                _ => None,
            })
            .collect::<Option<Vec<usize>>>()
            .and_then(|n| <[usize; 3]>::try_from(n).ok()),
        _ => None,
    }
    .ok_or_else(|| a.wrong_value("target"))?;
    if values.len() != 16 || dims != &[4, 4] {
        return Err(Refusal::owner(
            Class::Value,
            format!("Affine shape must be (4, 4), not {}", pyrepr::shape(dims)),
        ));
    }
    let mut affine = [[0.0; 4]; 4];
    for (i, x) in values.iter().enumerate() {
        affine[i / 4][i % 4] = *x;
    }
    Ok(Target::Grid(shape, affine))
}

/// `("python",)` (a file, an `Image`, a `Path`, a `pre_affine_name`), `("image", name)`,
/// `("spacing", (sx, sy, sz))` or `("grid", (shape, affine))`, as the shell resolved the target.
impl StageSpec for Resample {
    const SPEC: Spec = Spec {
        name: "Resample",
        options: &[
            Opt::required("target", Ty::Any),
            Opt::required("skip", Ty::Maybe(&Ty::Text)),
            Opt::required("image_interpolation", Ty::Text),
            Opt::required("label_interpolation", Ty::Text),
            Opt::required("scalars_only", Ty::Bool),
            Opt::required("antialias", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let skip = match a.value("skip")? {
            Meta::None => None,
            Meta::Str(n) => Some(n.clone()),
            _ => return Err(a.wrong_value("skip")),
        };
        let (onto, skip) = match a.value("target")? {
            Meta::List(l) | Meta::Tuple(l) => match &l[..] {
                [Meta::Str(k)] if k == "python" => {
                    return Err(Refusal::NeedsPython {
                        kind: "Resample".into(),
                    });
                }
                [Meta::Str(k), Meta::Str(n)] if k == "image" => {
                    (Onto::Image(n.clone()), Some(n.clone()))
                }
                [Meta::Str(k), v] if k == "spacing" => {
                    let t = numbers_of(v)
                        .and_then(|n| <[f64; 3]>::try_from(n).ok())
                        .ok_or_else(|| a.wrong_value("target"))?;
                    (Onto::Fixed(Target::Spacing(t)), skip)
                }
                [Meta::Str(k), v] if k == "grid" => (Onto::Fixed(grid_of(a, v)?), skip),
                _ => return Err(a.wrong_value("target")),
            },
            _ => return Err(a.wrong_value("target")),
        };
        Ok(Resample {
            onto,
            skip,
            image_interp: a.text("image_interpolation")?.to_owned(),
            label_interp: a.text("label_interpolation")?.to_owned(),
            scalars_only: a.flag("scalars_only")?,
            antialias: a.flag("antialias")?,
            select: select_of(a)?,
        })
    }
}

#[cfg(test)]
#[path = "resample_spec_tests.rs"]
mod tests;
