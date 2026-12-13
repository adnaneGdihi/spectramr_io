//! `KSpaceNormalizationTransform` (host: `project::kspace_norm`) on a device batch: the k-space
//! images (`(B, C, H, W, S)`, the host's name rule, batch order) divided by the per-item reference
//! scale and, under `log_scaling`, log-compressed; `kspace_source` takes its own scale. The
//! stamps are the host's: `kspace_scale` `(B,)` float32 and two host-side booleans.
//!
//! A scale is a float32 torch quantile, found by the radix selection over `m` keys per item (the
//! decimated sample past `QUANTILE_MAX_ELEMS`, as the host): in the `kspace` domain the keys are
//! the magnitude (complex, stacked pairs with `eps`, or `|x|`) over the optional centred patch; in
//! the image domains the RSS (or magnitude, one coil) of `ifft2c` of the kept k-space, which runs
//! through cuFFT. Params: `[b, eps, jobs, norms]`, then [`Job::LEN`] numbers per scale job and
//! [`Norm::LEN`] per normalized image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::norm::scale::Keep;
use super::super::super::kernels::select::quantile::{
    QUANTILE_MAX_ELEMS, decimated_len, torch_ranks_f32,
};
use super::super::project::kspace_norm::{KSPACE_KEYS, KSpaceNormalization, SOURCE};
use super::super::project::kspace_scale::{
    Domain, PatchDims, ScaleSpec, owner_magnitude_shape, unsupported,
};
pub use super::kspace_norm_job::{Job, Norm};
use super::{Call, Output, Plan, batch, build, built_shared, image_kind, input};

fn code(d: DType) -> Option<usize> {
    Some(match d {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::C64 => 2,
        DType::C128 => 3,
        _ => return None,
    })
}

fn names(call: &Call) -> Vec<String> {
    (call.inputs.iter())
        .filter(|(k, t)| {
            !k.ends_with(".affine") && (image_kind(call, 0, k).is_some() || t.shape.len() >= 4)
        })
        .map(|(k, _)| k.clone())
        .filter(|n| {
            let l = n.to_lowercase();
            l.contains("kspace") || KSPACE_KEYS.contains(&l.as_str())
        })
        .collect()
}

/// `ScaleSpec::of`'s refusals, then its job on item shape `sh` (`(C, H, W, S)`).
fn job(spec: &ScaleSpec, sh: &[usize], d: DType, read: usize, slot: usize) -> Result<Job> {
    if sh.len() != 4 {
        return Err(Error::Value(format!(
            "the k-space scale reads (C, H, W, S) images, not {sh:?}"
        )));
    }
    let n: usize = sh.iter().product();
    let mut j = Job {
        read,
        slot,
        n,
        ..Job::default()
    };
    let image = spec.domain != Domain::Kspace;
    j.dt = match code(d) {
        Some(3) if image => return Err(unsupported(d)),
        Some(c) => c,
        None => return Err(unsupported(d)),
    };
    let real = j.dt < 2;
    let count = if image {
        if real && !sh[0].is_multiple_of(2) {
            return Err(Error::Value(format!(
                "[kspace_image_domain_scale] a real k-space tensor must be Re/Im interleaved \
                 along channel_dim=0, and this one has {} channels. Serve it complex or \
                 interleaved, or declare data.processing.kspace_scale_domain: kspace.",
                sh[0]
            )));
        }
        j.image = true;
        (j.c, j.h, j.w, j.s) = (if real { sh[0] / 2 } else { sh[0] }, sh[1], sh[2], sh[3]);
        let cf = spec.center_fraction.unwrap_or(0.0);
        j.k = match spec.domain.keep(j.h, j.w, cf) {
            Keep::All => [0, j.h, 0, j.w],
            Keep::Rows(r) => [r.start, r.end, 0, j.w],
            Keep::Cols(c) => [0, j.h, c.start, c.end],
            Keep::Window(r, c) => [r.start, r.end, c.start, c.end],
        };
        j.s * j.h * j.w
    } else {
        let owner = if real {
            owner_magnitude_shape(sh)
        } else {
            sh.to_vec()
        };
        let pairs = real && owner != sh;
        let total = if pairs { n / 2 } else { n };
        j.mode = if !real {
            0
        } else if pairs {
            1
        } else {
            2
        };
        if pairs {
            // `real_magnitude`'s `(pre, 2, post)` split, rule for rule.
            let pre = match sh {
                [c, 2, ..] => *c,
                [2, ..] => 1,
                [c, ..] => c / 2,
                [] => 0,
            };
            j.post = n / (2 * pre.max(1));
        }
        let ms = match spec.patch {
            PatchDims::OwnerMagnitudeShape => owner,
            PatchDims::Spatial => [vec![total / (n / sh[0]).max(1)], sh[1..].to_vec()].concat(),
        };
        (j.a, j.d1, j.d2) = (ms[0], ms[1], ms[2]);
        j.r = ms[3..].iter().product();
        (j.c1, j.c2) = (j.d1, j.d2);
        if let (Some(cf), true) = (spec.center_fraction, spec.log_scaling) {
            let ch = ((j.d1 as f64 * cf) as usize).max(1);
            let cw = ((j.d2 as f64 * cf) as usize).max(1);
            if ch > j.d1 || cw > j.d2 {
                return Err(Error::Value(format!(
                    "center_fraction={cf} asks for a {ch}x{cw} centre patch of a {}x{} plane; \
                     a fraction in (0, 1] fits",
                    j.d1, j.d2
                )));
            }
            (j.s1, j.s2, j.c1, j.c2) = ((j.d1 - ch) / 2, (j.d2 - cw) / 2, ch, cw);
        }
        j.a * j.c1 * j.c2 * j.r
    };
    j.m = decimated_len(count, QUANTILE_MAX_ELEMS);
    j.step = if count > QUANTILE_MAX_ELEMS {
        count.div_ceil(QUANTILE_MAX_ELEMS)
    } else {
        1
    };
    (j.lo, j.hi, j.wt) = torch_ranks_f32(spec.percentile, j.m, QUANTILE_MAX_ELEMS)?;
    Ok(j)
}

pub fn describe(call: &Call) -> Result<Plan> {
    built_shared(call, |s: &KSpaceNormalization| {
        let sc = &s.scale;
        let dom = match sc.domain {
            Domain::Kspace => 0,
            Domain::Image => 1,
            Domain::Acs { rows } => 2 + u8::from(rows),
            Domain::AcsWindow => 4,
        };
        let cf = sc.center_fraction.map(f64::to_bits);
        let patch = sc.patch == PatchDims::Spatial;
        (
            sc.percentile.to_bits(),
            sc.eps.to_bits(),
            sc.log_scaling,
            cf,
            dom,
            patch,
            s.input_reference,
        )
    })?;
    let names = names(call);
    if names.is_empty() {
        return Ok(Plan::default());
    }
    let stage = build::<KSpaceNormalization>(call.items[0].clone())?;
    let spec = stage.scale;
    let b = batch(call)?;
    let reference = stage.reference(&names)?;
    let t = input(call, &reference)?;
    let mut jobs = vec![job(&spec, &t.shape[1..], t.dtype, 0, 0)?];
    let mut plan = Plan {
        reads: vec![reference.clone()],
        ..Plan::default()
    };
    let mut norms = Vec::new();
    for name in &names {
        let t = input(call, name)?;
        let slot = usize::from(name == SOURCE);
        let read = match plan.reads.iter().position(|r| r == name) {
            Some(i) => i,
            None => {
                plan.reads.push(name.clone());
                plan.reads.len() - 1
            }
        };
        if slot == 1 {
            jobs.push(job(&spec, &t.shape[1..], t.dtype, read, 1)?);
        }
        let dt = match code(t.dtype) {
            Some(c) => c,
            None => {
                return Err(Error::Type(format!(
                    "k-space normalization on the plane divides float or complex images, not {}",
                    t.dtype.name()
                )));
            }
        };
        let c0 = t.shape.get(1).copied().unwrap_or(0);
        let n: usize = t.shape[1..].iter().product();
        let (log, real) = (spec.log_scaling, dt < 2);
        if log && real && !(c0.is_multiple_of(2) && c0 > 0) {
            return Err(Error::Value(format!(
                "_log_magnitude_rescale expects an even channel count for real-stacked complex \
                 data, got {c0} along dim 0."
            )));
        }
        let (pre, post) = if real && log {
            (c0 / 2, n / c0)
        } else {
            (0, 0)
        };
        let out = plan.outputs.len();
        norms.push(Norm {
            read,
            out,
            dt,
            log,
            pre,
            post,
            n,
            slot,
        });
        plan.outputs.push(Output {
            key: name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
    }
    plan.outputs.push(Output {
        key: "kspace_scale".into(),
        shape: vec![b],
        dtype: DType::F32,
    });
    plan.params = vec![b as f64, spec.eps, jobs.len() as f64, norms.len() as f64];
    jobs.iter().for_each(|j| j.put(&mut plan.params));
    norms.iter().for_each(|n| n.put(&mut plan.params));
    plan.host = vec![
        (
            "kspace_log_scaled".into(),
            vec![Meta::Bool(spec.log_scaling); b],
        ),
        ("kspace_normalized".into(), vec![Meta::Bool(true); b]),
    ];
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: KSpaceNormalizationTransform status {code}")
}
