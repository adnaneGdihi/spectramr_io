//! `CoilCombineTransform` at the head mount on a batch (host: `project::coil_head*`): each listed
//! key's coil data `(B, C, H, W[, D])` as one step program the body runs (`coils::head`). The
//! modes, the served domain, the precision plan's held dtypes, the divisors and the coil-group
//! layout are the host's; `phase_reference_rss` and a half-precision plan raise (no device path
//! yet). FFT steps match the host within the CoilCombine tolerance; every other step is bitwise.
//! Params per key (from index 1, 12 each): `[load, t64, c, ifft, reduce, groups, strided,
//! tokspace, post_mag, emit, x64, divisors]`.

use super::super::super::coils::kspace::Pairing;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::project::coil_head::{HeadMode, Served};
use super::super::project::coil_head_axes::{Axes, Channels, CombineIn};
use super::super::project::combine_spec::CoilStage;
use super::{Call, Output, Plan, batch, has, image5};

/// The program marker in `params[0]` (the chain's method index is below it).
pub const HEAD: f64 = 100.0;

type Head = (
    HeadMode,
    Vec<String>,
    Served,
    PrecisionPlan,
    bool,
    Vec<String>,
    Option<String>,
);

pub(super) fn head(s: &CoilStage) -> Option<Head> {
    let CoilStage::Head(h) = s else { return None };
    Some((
        h.mode,
        h.keys.clone(),
        h.served.clone(),
        h.plan.clone(),
        h.phase_ref.is_some(),
        h.divisors.clone(),
        h.layout_key.clone(),
    ))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!(
        "CoilCombineTransform head: {what} has no CUDA path yet"
    ))
}

/// One key's program: `(params, output channels, d_out, output dtype)`, or `None` (unchanged).
struct Step {
    p: [f64; 12],
    ch: usize,
    d: usize,
    dtype: DType,
}

fn real_of(t: bool) -> DType {
    if t { DType::F64 } else { DType::F32 }
}

fn held(plan: &PrecisionPlan, stored: DType) -> Result<DType> {
    match plan.float_dtype(stored) {
        DType::F16 => Err(unsupported("a half-precision plan")),
        d => Ok(d),
    }
}

#[allow(clippy::too_many_lines)]
fn program(
    mode: HeadMode,
    t: &super::TensorDesc,
    [ch, _, w, d]: [usize; 4],
    kspace: bool,
    plan: &PrecisionPlan,
    groups: Option<(usize, usize)>,
) -> Result<Option<Step>> {
    let mut p = [0.0; 12];
    let (complex, real) = (
        t.dtype.is_complex(),
        matches!(t.dtype, DType::F32 | DType::F64),
    );
    let set = |p: &mut [f64; 12], i: usize, v: f64| p[i] = v;
    // load, precision, coils
    let (t64, c) = match t.dtype {
        DType::C64 => (false, ch),
        DType::C128 => (true, ch),
        DType::F32 | DType::F64 if ch % 2 == 0 => (t.dtype == DType::F64, ch / 2),
        DType::F32 | DType::F64 => (held(plan, t.dtype)? == DType::F64, ch),
        _ => (false, ch),
    };
    let load = match t.dtype {
        DType::C64 => 0.0,
        DType::C128 => 1.0,
        DType::F32 if ch % 2 == 0 => 2.0,
        DType::F64 if ch % 2 == 0 => 3.0,
        DType::F32 => 4.0,
        _ => 5.0,
    };
    set(&mut p, 0, load);
    set(&mut p, 1, f64::from(u8::from(t64)));
    set(&mut p, 2, c as f64);
    set(&mut p, 5, 1.0);
    let tr = real_of(t64);
    let rss = |p: &mut [f64; 12], ifft: bool| {
        p[3] = f64::from(u8::from(ifft));
        p[4] = 1.0;
    };
    let emit = |p: &mut [f64; 12], e: f64, x: DType| {
        p[9] = e;
        p[10] = f64::from(u8::from(x == DType::F64));
    };
    let tokspace = |p: &mut [f64; 12], pairing: Pairing| -> Result<usize> {
        if pairing == Pairing::SliceInterleave && d % 2 == 0 {
            if w == 2 {
                return Err(Error::Unsupported(
                    "rss with the owner's pairing on W = 2 (read as a trailing re/im pair)".into(),
                ));
            }
            p[7] = 2.0;
            return Ok(d / 2);
        }
        p[7] = 1.0;
        Ok(d)
    };
    if let Some((coils, g)) = groups {
        if kspace || !complex {
            return Err(Error::Value(format!(
                "CoilCombineTransform layout: groups are reduced from complex coil images, got {} {}",
                if kspace { "k-space" } else { "image" },
                t.dtype.name()
            )));
        }
        if coils.checked_mul(g) != Some(ch) {
            return Err(Error::Value(format!(
                "CoilCombineTransform layout [{coils}, {g}] does not match {ch} channels"
            )));
        }
        rss(&mut p, false);
        p[5] = g as f64;
        p[6] = 1.0;
        let x = held(plan, tr)?;
        emit(&mut p, 2.0, x);
        return Ok(Some(Step {
            p,
            ch: g,
            d,
            dtype: x,
        }));
    }
    if let HeadMode::Axes(a) = mode {
        return axes(a, p, (c, d), kspace, plan, tokspace).map(Some);
    }
    match mode {
        HeadMode::None => return Ok(None),
        HeadMode::PhaseReferenceRss | HeadMode::Axes(_) => return Err(unsupported("this mode")),
        _ => {}
    }
    let magnitude = matches!(
        mode,
        HeadMode::Rss(_) | HeadMode::RssImage | HeadMode::Magnitude
    );
    if !complex {
        if !magnitude || ch < 2 {
            return Ok(None);
        }
        if !real {
            return Err(Error::Unsupported(format!(
                "coil RSS of real {}",
                t.dtype.name()
            )));
        }
        rss(&mut p, ch % 2 == 0 && kspace && mode == HeadMode::RssImage);
        let x = if ch % 2 == 0 { held(plan, tr)? } else { tr };
        emit(&mut p, 2.0, x);
        return Ok(Some(Step {
            p,
            ch: 1,
            d,
            dtype: x,
        }));
    }
    match mode {
        HeadMode::Flatten => {
            let x = held(plan, tr)?;
            emit(&mut p, 1.0, x);
            Ok(Some(Step {
                p,
                ch: 2 * c,
                d,
                dtype: x,
            }))
        }
        HeadMode::Svd if kspace => Ok(None),
        HeadMode::Rss(pairing) if kspace => {
            rss(&mut p, true);
            let dd = tokspace(&mut p, pairing)?;
            emit(&mut p, 1.0, tr);
            Ok(Some(Step {
                p,
                ch: 2,
                d: dd,
                dtype: tr,
            }))
        }
        _ => {
            rss(&mut p, kspace && mode == HeadMode::RssImage);
            let x = if mode == HeadMode::Magnitude {
                tr
            } else {
                held(plan, tr)?
            };
            emit(&mut p, 2.0, x);
            Ok(Some(Step {
                p,
                ch: 1,
                d,
                dtype: x,
            }))
        }
    }
}

fn axes(
    a: Axes,
    mut p: [f64; 12],
    (c, d): (usize, usize),
    kspace: bool,
    plan: &PrecisionPlan,
    tokspace: impl Fn(&mut [f64; 12], Pairing) -> Result<usize>,
) -> Result<Step> {
    let tr = real_of(p[1] == 1.0);
    let complex_in = p[0] < 4.0;
    let not_complex = || {
        Error::Value(format!(
            "expected a complex tensor, got torch.{}",
            tr.name()
        ))
    };
    let (mut ch, mut dd, mut is_complex) = (c, d, complex_in);
    match a.combine {
        CombineIn::Keep => {}
        CombineIn::Source | CombineIn::Image => {
            if a.combine == CombineIn::Image && kspace && !complex_in {
                return Err(Error::Unsupported(
                    "a coil plan's image-domain combine of real k-space (the owner reinterprets it)"
                        .into(),
                ));
            }
            p[3] = f64::from(u8::from(a.combine == CombineIn::Image && kspace));
            p[4] = 1.0;
            (ch, is_complex) = (1, false);
        }
        CombineIn::KSpace => {
            if kspace && !complex_in {
                return Err(Error::Unsupported(
                    "a coil plan's image-domain combine of real k-space (the owner reinterprets it)"
                        .into(),
                ));
            }
            p[3] = f64::from(u8::from(kspace));
            p[4] = 1.0;
            dd = tokspace(&mut p, a.pairing)?;
            (ch, is_complex) = (1, true);
        }
    }
    let x64 = |x: DType| f64::from(u8::from(x == DType::F64));
    let (emit, ch, dtype) = match (a.channels, is_complex) {
        (Channels::Complex, true) => (
            0.0,
            ch,
            if tr == DType::F64 {
                DType::C128
            } else {
                DType::C64
            },
        ),
        (Channels::Complex, false) => (2.0, ch, tr),
        (Channels::Magnitude, false) => (2.0, ch, held(plan, tr)?),
        (Channels::RealInterleaved, true) => (1.0, 2 * ch, held(plan, tr)?),
        (Channels::RealInterleaved, false) => return Err(not_complex()),
        (Channels::Magnitude, true) => {
            if p[4] == 0.0 {
                p[4] = 2.0;
            } else {
                p[8] = 1.0;
            }
            (2.0, ch, held(plan, tr)?)
        }
    };
    p[9] = emit;
    p[10] = x64(if dtype.is_complex() { tr } else { dtype });
    Ok(Step {
        p,
        ch,
        d: dd,
        dtype,
    })
}

pub fn describe(call: &Call, h: Head) -> Result<Plan> {
    let (mode, keys, served, plan, phase_ref, divisors, layout_key) = h;
    if phase_ref {
        return Err(unsupported("method 'phase_reference_rss'"));
    }
    let b = batch(call)?;
    let kspace = match &served {
        Served::KSpace => true,
        Served::Image => false,
        Served::ByImageKey(k) => !has(call, k),
    };
    let mut out = Plan {
        params: vec![HEAD],
        status: false,
        ..Plan::default()
    };
    if mode == HeadMode::None {
        return Ok(Plan::default());
    }
    let by = super::coil_head_meta::divisors(call, &divisors, keys.len())?;
    out.drops.extend(divisors.iter().cloned());
    // The divisors path returns before the host reads the layout, so it leaves it in place.
    let groups = match (&layout_key, divisors.is_empty()) {
        (Some(k), true) => {
            out.drops.push(k.clone());
            Some(super::coil_head_meta::layout(call, k)?)
        }
        _ => None,
    };
    for (i, key) in keys.iter().enumerate() {
        let Some(t) = call.inputs.iter().find(|(n, _)| n == key).map(|(_, t)| t) else {
            continue;
        };
        let [_, ch, h, w, d] = image5(call.name, key, t)?;
        if !divisors.is_empty() && !t.dtype.is_complex() {
            return Err(Error::Value(format!(
                "CoilCombineTransform divisors scale a complex key's RSS; {key:?} is {}",
                t.dtype.name()
            )));
        }
        let mode = if divisors.is_empty() {
            mode
        } else {
            HeadMode::RssImage
        };
        let Some(mut s) = program(mode, t, [ch, h, w, d], kspace, &plan, groups)? else {
            continue;
        };
        s.p[11] = divisors.len() as f64;
        for k in 0..b {
            for v in &by {
                out.tables.extend_from_slice(&v[k][i].to_le_bytes());
            }
        }
        let mut shape = t.shape.clone();
        shape[1] = s.ch;
        if shape.len() == 5 {
            shape[4] = s.d;
        }
        out.reads.push(key.clone());
        out.outputs.push(Output {
            key: key.clone(),
            shape,
            dtype: s.dtype,
        });
        out.params.extend(s.p);
    }
    Ok(out)
}
