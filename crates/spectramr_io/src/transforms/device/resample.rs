//! `Resample` on the device (`stage::resample`): each selected image resampled onto a spacing, a
//! `(shape, affine)` grid or another image's grid with `kernels::interp`'s identity-map scanlines
//! (`rs_lines`, `rs_sample_<pixel>`), in the image's own dtype, and its affine replaced. Scalar
//! images take the image interpolation, label maps the label one (skipped under
//! `scalars_only`). The grids come from each item's host affine (`<key>.affine` meta), so items
//! may differ in geometry but must reach one output shape.
//!
//! `antialias` smooths a scalar image first with ITK's recursive Gaussian (`aa_pass_<pixel>`,
//! three passes along axes 2, 0, 1) and resamples the float32 result into float32.
//!
//! Tables, per resampled image `j`: `B` rows of `RS_ROW` float64 (`row`), then `B` output affines
//! (16 float64 each), then for an antialiased image `B` sets of 3 x 20 recursive coefficients.
//! Params, `RS_PARAMS` per image: rows offset, affines offset (bytes), interpolation mode (0
//! nearest, 1 linear, 2 cubic B-spline through `bs_lift`/`bs_line`/`rs_bspline`), output `x y z`,
//! output scanlines per item (`y z`), the coefficients' offset (-1: not antialiased).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::kernels::conv::recursive::{PASSES, RecursiveGaussian, at_least_four};
use super::super::super::kernels::interp::grid::Maps;
use super::super::super::kernels::interp::{Interp, interp_of};
use super::super::super::sample::itk_grid::affine_of;
use super::super::stage::StageSpec;
use super::super::stage::resample::{Onto, Resample, missing_target, pixel_type_refusal};
use super::super::warp::{Target, antialias_sigmas, resample_grids};
use super::crop_pad::selected;
use super::{Call, Output, Plan, build, host_affine, image_kind, image5, input};

/// `kernels::interp`'s float64 row per item, as `backend::cuda::transforms::resample::row`.
pub const RS_ROW: usize = 33;

/// Params per resampled image.
pub const RS_PARAMS: usize = 8;

/// The `rs_sample` kernel of a dtype the host resamples, or the host's refusal.
pub fn pixel_tag(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "rs_sample",
        DType::F64 => "rs_sample_f8",
        DType::I8 => "rs_sample_i1",
        DType::U8 => "rs_sample_u1",
        DType::I16 => "rs_sample_i2",
        DType::I32 => "rs_sample_i4",
        DType::I64 => "rs_sample_i8",
        other => return Err(pixel_type_refusal(other)),
    })
}

/// One item's row: out origin and to_point, in origin and to_index, in and out sizes, then the
/// source, destination and scanline offsets.
pub fn row(g: &mut Vec<f64>, out: &Maps, inp: &Maps, off: [usize; 3]) {
    g.extend(out.origin);
    g.extend(out.to_point.iter().flatten());
    g.extend(inp.origin);
    g.extend(inp.to_index.iter().flatten());
    g.extend(inp.size.map(|v| v as f64));
    g.extend(out.size.map(|v| v as f64));
    g.extend(off.map(|v| v as f64));
}

/// Item `k`'s host affine of `key`, which the device grids need.
fn affine(call: &Call, k: usize, key: &str) -> Result<Affine> {
    host_affine(call, k, key)?.ok_or_else(|| {
        Error::Unsupported(format!(
            "{}: {key} carries no affine; the device resamples the collate's image dicts",
            call.name
        ))
    })
}

fn target(call: &Call, s: &Resample, k: usize) -> Result<Target> {
    match &s.onto {
        Onto::Fixed(Target::Spacing(v)) => Ok(Target::Spacing(*v)),
        Onto::Fixed(Target::Grid(n, a)) => Ok(Target::Grid(*n, *a)),
        Onto::Image(n) => {
            let Some((_, t)) = call.inputs.iter().find(|(key, _)| key == n) else {
                return Err(missing_target(n));
            };
            let d = image5(call.name, n, t)?;
            Ok(Target::Grid([d[2], d[3], d[4]], affine(call, k, n)?))
        }
    }
}

/// One selected image's `(mode, antialias)` (mode 0 nearest, 1 linear, 2 cubic B-spline), or
/// `None` when the stage leaves it as it is.
fn interp(call: &Call, s: &Resample, key: &str) -> Result<Option<(usize, bool)>> {
    let kinds: Vec<Option<&str>> = (0..call.items.len())
        .map(|k| image_kind(call, k, key))
        .collect();
    if kinds.iter().any(|k| *k != kinds[0]) {
        return Err(Error::Unsupported(format!(
            "{}: {key} is a label map on some items and not others",
            call.name
        )));
    }
    let scalar = kinds[0] != Some("label");
    if !scalar && s.scalars_only {
        return Ok(None);
    }
    let it = if scalar {
        &s.image_interp
    } else {
        &s.label_interp
    };
    match interp_of(it)? {
        Interp::Nearest => Ok(Some((0, scalar && s.antialias))),
        Interp::Linear => Ok(Some((1, scalar && s.antialias))),
        Interp::BSpline => Ok(Some((2, scalar && s.antialias))),
    }
}

/// The plan of `s` over `call` (shared with `Resize`, which resamples onto a spacing).
pub fn plan_of(
    call: &Call,
    s: &Resample,
    targets: &dyn Fn(usize) -> Result<Target>,
) -> Result<Plan> {
    let b = call.items.len();
    let mut plan = Plan::default();
    for (key, t) in call.inputs {
        if image_kind(call, 0, key).is_none()
            || s.skip.as_deref() == Some(key.as_str())
            || !selected(&s.select, key)
        {
            continue;
        }
        let Some((mode, aa)) = interp(call, s, key)? else {
            continue;
        };
        pixel_tag(t.dtype)?;
        let d = image5(call.name, key, input(call, key)?)?;
        let (c, size) = (d[1], [d[2], d[3], d[4]]);
        let (mut rows, mut affines, mut out): (Vec<f64>, Vec<f64>, _) =
            (Vec::new(), Vec::new(), None);
        let mut coeffs: Vec<f64> = Vec::new();
        for k in 0..b {
            let (src, dst) = resample_grids(&affine(call, k, key)?, size, &targets(k)?)?;
            let o = dst.size;
            if out.is_some_and(|f| f != o) {
                return Err(Error::Unsupported(format!(
                    "{}: {key} reaches shapes {:?} and {o:?}; one device batch has one shape",
                    call.name,
                    out.unwrap_or_default()
                )));
            }
            out = Some(o);
            let (vin, vout) = (size.iter().product::<usize>(), o.iter().product::<usize>());
            row(
                &mut rows,
                &dst.maps()?,
                &src.maps()?,
                [k * c * vin, k * c * vout, k * o[1] * o[2]],
            );
            affines.extend(affine_of(&dst).iter().flatten());
            if aa {
                at_least_four(size)?;
                let sigma = antialias_sigmas(&src, &dst);
                for a in PASSES {
                    coeffs.extend(RecursiveGaussian::new(sigma[a], src.spacing[a])?.table());
                }
            }
        }
        let o = out.unwrap_or(size);
        if t.shape.len() == 4 && o[2] != 1 {
            return Err(Error::Unsupported(format!(
                "{}: {key} resampled to depth {} is not a 2-D batch",
                call.name, o[2]
            )));
        }
        let at = plan.tables.len();
        plan.tables
            .extend(rows.iter().flat_map(|v| v.to_ne_bytes()));
        let aff = plan.tables.len();
        plan.tables
            .extend(affines.iter().flat_map(|v| v.to_ne_bytes()));
        let p = [at, aff, mode, o[0], o[1], o[2], o[1] * o[2]];
        plan.params.extend(p.map(|v| v as f64));
        plan.params
            .push(if aa { plan.tables.len() as f64 } else { -1.0 });
        plan.tables
            .extend(coeffs.iter().flat_map(|v| v.to_ne_bytes()));
        let mut shape = t.shape.clone();
        shape[2..].copy_from_slice(&o[..t.shape.len() - 2]);
        plan.reads.push(key.clone());
        plan.outputs.push(Output {
            key: key.clone(),
            shape,
            dtype: if aa { DType::F32 } else { t.dtype },
        });
        plan.outputs.push(Output {
            key: format!("{key}.affine"),
            shape: vec![b, 4, 4],
            dtype: DType::F64,
        });
    }
    Ok(plan)
}

/// The one stage every item shares (their options must agree).
pub fn shared<S: StageSpec>(call: &Call) -> Result<S> {
    if call.items.iter().any(|o| *o != call.items[0]) {
        return Err(Error::Unsupported(format!(
            "{}: the items of one device call must share the stage's options",
            call.name
        )));
    }
    build::<S>(call.items[0].clone())
}

pub fn describe(call: &Call) -> Result<Plan> {
    let s: Resample = shared(call)?;
    let mut plan = plan_of(call, &s, &|k| target(call, &s, k))?;
    keep_unchanged_affines(call, &mut plan)?;
    Ok(plan)
}

/// The lift's write-back (`py::classes::lift`) sets an image's affine only when it differs by
/// value from the input's, so an output equal to it (-0.0 against +0.0 included) keeps the
/// input's bytes. Applied to the final output affines.
pub fn keep_unchanged_affines(call: &Call, plan: &mut Plan) -> Result<()> {
    for j in 0..plan.reads.len() {
        for k in 0..call.items.len() {
            let a = affine(call, k, &plan.reads[j])?;
            let at = plan.params[RS_PARAMS * j + 1] as usize + 128 * k;
            let out: Vec<f64> = (plan.tables[at..at + 128].chunks(8))
                .map(|c| f64::from_ne_bytes(c.try_into().unwrap_or_default()))
                .collect();
            if out.iter().zip(a.iter().flatten()).all(|(o, i)| o == i) {
                let bytes = a.iter().flatten().flat_map(|x| x.to_ne_bytes());
                plan.tables.splice(at..at + 128, bytes);
            }
        }
    }
    Ok(())
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: Resample status {code}")
}
