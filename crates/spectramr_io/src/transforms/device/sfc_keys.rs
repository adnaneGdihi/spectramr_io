//! `SfcConformalFmriKeys` on a batch (`project::sfc_keys`): each item is the host stage's item
//! (its tensors are `shape[1..]`, its labels its own meta), and every key it attaches comes back
//! stacked on the batch axis. The keys are decided by the host's own `SfcKeys::want`, from shapes,
//! dtypes and options only; the device builds the values.
//!
//! - `conformal_jacobian` `(B, n, 1, H, W)`, `cortex_flatten_grid` `(B, n, 64, 64, 2)` and
//!   `design_matrix` `(B, n, T)` are computed per element by kernels (the host's float32 and
//!   float64 arithmetic, operation for operation); `J` reports a status (not finite; below
//!   `dc_alpha / 2`).
//! - `scanner_id`, `site_id` (`int64`) and `field_strength` (`float32`) are host tables: a blake2b
//!   of a label string and a parsed number have no device form. They are uploaded into their
//!   outputs, `(B, n)`.
//! - An override tensor is copied to its key as is. The ids and field strength are device tensors
//!   here, where the host's are CPU tensors.
//!
//! Params: `[map (0 radial, 1 mobius), radius or Re a, Im a, dc_alpha / 2]`, then `[kind, x, y]`
//! per output. Tables: each uploaded output's bytes, in output order.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::sfc_keys::{SfcKeys, TensorInfo, Value, View, Want};
use super::super::project::sfc_keys_conformal::ConformalMap;
use super::super::project::sfc_keys_values::GRID;
use super::heads::shared_options;
use super::{Call, MsgCtx, Output, Plan, Reasons, batch, build, input, meta};

pub const NOT_FINITE: i32 = 1;
pub const TOO_SMALL: i32 = 2;
pub const REASONS: Reasons = &[
    (
        NOT_FINITE,
        NOT_FINITE,
        "the conformal Jacobian is not finite at a k-space sample",
    ),
    (
        TOO_SMALL,
        TOO_SMALL,
        "the conformal Jacobian falls below dc_alpha / 2",
    ),
];

/// Params before the per-output records, and a record's length.
pub const HEAD: usize = 4;
pub const REC: usize = 3;
/// A record's kind: `[JACOBIAN, 0 f32 / 1 f64, 0]`, `[GRID, tag, 0]`, `[DESIGN, tag, T]`,
/// `[UPLOAD, 0, 0]` (the next table bytes), `[PASS, read index, 0]`; a tag is `f64 + 2 complex`.
pub const JACOBIAN: f64 = 0.0;
pub const GRID_KIND: f64 = 1.0;
pub const DESIGN: f64 = 2.0;
pub const UPLOAD: f64 = 3.0;
pub const PASS: f64 = 4.0;

/// Item `k` as the host stage sees it.
struct Item<'a> {
    call: &'a Call<'a>,
    k: usize,
}

impl View for Item<'_> {
    fn get(&self, key: &str) -> Option<Value<'_>> {
        let image = meta(self.call, self.k, &format!("{key}.type")).is_some();
        match self.call.inputs.iter().find(|(n, _)| n == key) {
            Some(_) if image => Some(Value::Opaque),
            Some((_, t)) => Some(Value::Tensor(TensorInfo::of(t.dtype, &t.shape[1..]))),
            None => meta(self.call, self.k, key).map(Value::Plain),
        }
    }
}

fn tag(dtype: DType) -> f64 {
    f64::from(u8::from(matches!(dtype, DType::F64 | DType::C128)))
        + 2.0 * f64::from(u8::from(matches!(dtype, DType::C64 | DType::C128)))
}

fn disagree(key: &str) -> Error {
    Error::Unsupported(format!(
        "SfcConformalFmriKeys: the items of one device call must attach the same keys; {key:?} differs"
    ))
}

/// What the items agree on for output `i`: the first item's want, with the rest checked.
fn column<'a>(per: &'a [Vec<(&'static str, Want)>], i: usize) -> Result<Vec<&'a Want>> {
    let key = per[0][i].0;
    per.iter()
        .map(|item| match item.get(i) {
            Some((k, want)) if *k == key && item.len() == per[0].len() => Ok(want),
            _ => Err(disagree(key)),
        })
        .collect()
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st: SfcKeys = build(shared_options(call)?.clone())?;
    let b = batch(call)?;
    let per = (0..b)
        .map(|k| st.want(&Item { call, k }))
        .collect::<Result<Vec<_>>>()?;
    let mut p = Plan {
        params: head(&st),
        ..Plan::default()
    };
    for i in 0..per[0].len() {
        let key = per[0][i].0;
        let col = column(&per, i)?;
        let (shape, dtype, rec) = match col[0] {
            Want::Jacobian(j) => {
                if col
                    .iter()
                    .any(|w| !matches!(w, Want::Jacobian(o) if o == j))
                {
                    return Err(disagree(key));
                }
                p.status = true;
                let dt = if j.f32_out { DType::F32 } else { DType::F64 };
                (
                    vec![b, j.b, 1, j.h, j.w],
                    dt,
                    [JACOBIAN, f64::from(u8::from(!j.f32_out)), 0.0],
                )
            }
            Want::Grid { b: n, dtype } => (
                vec![b, *n, GRID, GRID, 2],
                *dtype,
                [GRID_KIND, tag(*dtype), 0.0],
            ),
            Want::Design { b: n, dtype } => (
                vec![b, *n, st.n_timepoints],
                *dtype,
                [DESIGN, tag(*dtype), st.n_timepoints as f64],
            ),
            Want::Ids(first) => {
                for w in &col {
                    let Want::Ids(v) = w else {
                        return Err(disagree(key));
                    };
                    if v.len() != first.len() {
                        return Err(disagree(key));
                    }
                    p.tables.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                (vec![b, first.len()], DType::I64, [UPLOAD, 0.0, 0.0])
            }
            Want::Field(first) => {
                for w in &col {
                    let Want::Field(v) = w else {
                        return Err(disagree(key));
                    };
                    if v.len() != first.len() {
                        return Err(disagree(key));
                    }
                    p.tables.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                (vec![b, first.len()], DType::F32, [UPLOAD, 0.0, 0.0])
            }
            Want::Pass(from) => {
                let t = input(call, from)?;
                let at = p.reads.iter().position(|r| r == from).unwrap_or_else(|| {
                    p.reads.push((*from).into());
                    p.reads.len() - 1
                });
                (t.shape.clone(), t.dtype, [PASS, at as f64, 0.0])
            }
        };
        p.outputs.push(Output {
            key: key.into(),
            shape,
            dtype,
        });
        p.params.extend(rec);
    }
    Ok(p)
}

fn head(st: &SfcKeys) -> Vec<f64> {
    let Some(c) = &st.conformal else {
        return vec![0.0; HEAD];
    };
    match c.map {
        ConformalMap::Radial { radius } => vec![0.0, radius, 0.0, c.dc_alpha / 2.0],
        ConformalMap::Mobius { re, im, .. } => vec![1.0, re, im, c.dc_alpha / 2.0],
    }
}

/// The owner's text from the item's aux slots: `[row, column]` or `[minimum, 0]`.
pub fn message(code: i32, m: &MsgCtx) -> String {
    let file_id = m.file_id;
    let Some(c) = build::<SfcKeys>(m.item.to_vec())
        .ok()
        .and_then(|s| s.conformal)
    else {
        return format!("{file_id}: SfcConformalFmriKeys status {code}");
    };
    let e = match code {
        NOT_FINITE => c.not_finite(m.aux[0] as usize, m.aux[1] as usize),
        _ => c.too_small(m.aux[0]),
    };
    format!("{file_id}: {e}")
}
