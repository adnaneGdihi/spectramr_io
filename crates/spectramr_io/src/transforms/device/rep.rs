//! `ComplementaryRepMasking` on a batch (host: `project::rep_masking`), the `cartesian_1d`
//! pattern: per item and slice, the column support of `input`, the ACS band, the native Philox
//! permutations of `masks::rep_draw::Draw::lines` and the `(M1, M2)` pair of `masks::rep::pair_1d`.
//! Writes, in the host's order: `realised_acceleration` `(B,)`, `input` and `input_alt` (times
//! `M1`), `mask` (M1), `measured_kspace` (the masked input), `loss_mask` (M2) and
//! `support_mask`, the masks float32 `(B, 1, H, W, S)`.
//!
//! The 2-D patterns (`poisson_disk`, `radial`/`golden_angle`, `spiral`) draw a Poisson disc or a
//! trajectory ladder on the host and raise here by name; replayed (owner) draws are the host's.
//!
//! Tables: each item's stream keys, `(B, S, 2)` `u64` (`m1`, `m2`). Params: `[acceleration,
//! mode, acs_lo, acs_hi]`. Status per item: 1 when the ACS lines fill a slice's line budget.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::Pattern;
use super::super::super::masks::rules::{AcsRule, acs_lines};
use super::super::super::rng::{DrawId, Item};
use super::super::project::rep_masking::ComplementaryRepMasking as Rep;
use super::{Call, Output, Plan, build, has, image5, input, mask_like, meta, same_as};

pub const ACS_FILLS: i32 = 1;

pub const REASONS: super::Reasons = &[(
    ACS_FILLS,
    ACS_FILLS,
    "the ACS lines fill a slice's line budget (lower center_fraction)",
)];

/// The device's mode code (`rep.cu`).
fn mode_code(m: Mode) -> f64 {
    match m {
        Mode::Independent => 0.0,
        Mode::Same => 1.0,
        Mode::FullTarget => 2.0,
        Mode::Complementary => 3.0,
    }
}

fn file_id(call: &Call, k: usize) -> Result<String> {
    match meta(call, k, "file_id") {
        Some(Meta::Str(v)) => Ok(v.clone()),
        Some(Meta::Int(v)) => Ok(v.to_string()),
        None | Some(Meta::None) => {
            let mut keys: Vec<&str> = call.inputs.iter().map(|(k, _)| k.as_str()).collect();
            keys.extend(
                call.meta
                    .get(k)
                    .into_iter()
                    .flatten()
                    .map(|(k, _)| k.as_str()),
            );
            keys.sort_unstable();
            Err(Error::Value(format!(
                "complementary_rep_masking seeds its masks from `file_id` so that validation is \
                 reproducible, and this subject carries none (keys: {keys:?})."
            )))
        }
        Some(_) => Err(Error::Type(
            "ComplementaryRepMasking on the plane seeds from a str or int file_id".into(),
        )),
    }
}

fn slice_index(call: &Call, k: usize) -> Result<Option<i64>> {
    Ok(match meta(call, k, "slice_index") {
        None | Some(Meta::None) => None,
        Some(Meta::Int(v)) => Some(*v),
        Some(Meta::Float(v)) => Some(v.trunc() as i64),
        Some(m) => {
            return Err(Error::Type(format!(
                "slice_index must be a host number on the device path, got {m:?}"
            )));
        }
    })
}

/// The stage every item builds, which must be one (its options are the stage's).
fn stage(call: &Call) -> Result<Rep> {
    let mut first: Option<Rep> = None;
    for o in call.items {
        let r = build::<Rep>(o.clone())?;
        if let Some(f) = &first {
            let key = |r: &Rep| (r.acceleration, r.center_fraction, r.mode, r.seed, r.pattern);
            if key(f) != key(&r) {
                return Err(Error::Unsupported(
                    "ComplementaryRepMasking: the items of one device call must share the \
                     stage's options"
                        .into(),
                ));
            }
        } else {
            first = Some(r);
        }
    }
    first.ok_or_else(|| Error::Value("ComplementaryRepMasking: no items".into()))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let rep = stage(call)?;
    if rep.pattern != Pattern::Lines {
        return Err(Error::Unsupported(format!(
            "ComplementaryRepMasking pattern {:?} has no CUDA path (its mask is a Poisson disc or \
             a trajectory ladder drawn on the host); the device runs 'cartesian_1d'",
            rep.pattern_name
        )));
    }
    let x = input(call, "input")?;
    let [b, _, _, w, s] = image5(call.name, "input", x)?;
    if x.dtype == DType::Bool {
        return Err(Error::Type("a bool image is not k-space".into()));
    }
    let mut outputs = vec![
        Output {
            key: "realised_acceleration".into(),
            shape: vec![b],
            dtype: DType::F32,
        },
        same_as("input", x),
    ];
    let mut reads = vec!["input".to_string()];
    if has(call, "input_alt") {
        let alt = input(call, "input_alt")?;
        let d = image5(call.name, "input_alt", alt)?;
        if d[2..] != image5(call.name, "input", x)?[2..] || d[0] != b {
            return Err(Error::Unsupported(format!(
                "ComplementaryRepMasking: input_alt {:?} does not share input's batch and grid \
                 {:?}",
                alt.shape, x.shape
            )));
        }
        if alt.dtype == DType::Bool {
            return Err(Error::Type("a bool image is not k-space".into()));
        }
        reads.push("input_alt".into());
        outputs.push(same_as("input_alt", alt));
    }
    outputs.extend([
        mask_like("mask", x),
        same_as("measured_kspace", x),
        mask_like("loss_mask", x),
        mask_like("support_mask", x),
    ]);
    let mut keys = Vec::with_capacity(16 * b * s);
    for k in 0..b {
        let fid = file_id(call, k)?;
        let ids: Vec<i64> = match (s, slice_index(call, k)?) {
            (1, Some(i)) => vec![i],
            _ => (0..s as i64).collect(),
        };
        for id in ids {
            for tag in ["m1", "m2"] {
                let draw = DrawId::RepMask {
                    file_id: &fid,
                    slice: id,
                    tag,
                };
                let seed = draw.stream(Item::Int(i128::from(rep.seed)))?.seed();
                keys.extend_from_slice(&seed.to_le_bytes());
            }
        }
    }
    let acs = acs_lines(w, rep.center_fraction, AcsRule::RoundOnDc { min: 0 });
    Ok(Plan {
        warnings: Vec::new(),
        host: Vec::new(),
        drops: Vec::new(),
        like: ["mask", "measured_kspace", "loss_mask", "support_mask"]
            .map(|k| super::like(k, "input", "intensity"))
            .to_vec(),
        reads,
        outputs,
        tables: keys,
        status: true,
        params: vec![
            rep.acceleration,
            mode_code(rep.mode),
            acs.start as f64,
            acs.end as f64,
        ],
    })
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    match code {
        ACS_FILLS => format!(
            "{file_id}: complementary_rep_masking: the ACS lines fill the line budget of a \
             slice's supported lines, so the mask would be the ACS alone. Lower center_fraction."
        ),
        c => format!("{file_id}: ComplementaryRepMasking status {c}"),
    }
}
