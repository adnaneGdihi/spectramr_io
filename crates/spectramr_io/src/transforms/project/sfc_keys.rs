//! `SfcKeys`: the batch keys of `SFCConformalFMRIKeysWrapper` (`data/builders/sfc_conformal_fmri_keys_wrapper.py`
//! over `data/transforms/sfc_conformal_fmri_keys.py`), one flag per key, attached in the owner's
//! order: `conformal_jacobian`, `cortex_flatten_grid`, `design_matrix`, `scanner_id`, `site_id`,
//! `field_strength`.
//!
//! - A tensor is an `Entry::Array`; an image is not (the owner reads `isinstance(x, Tensor)`).
//!   The reference is the first of `image`, `input`, `target` that is a tensor; the batch size is
//!   the leading dimension of the first of those or `kspace`, else 1.
//! - `conformal_jacobian`: kept when present; else the `_conformal_jacobian_override` tensor (as
//!   is, unchecked); else `(B, 1, H, W)` from the declared `conformal_map` (`sfc_keys_conformal`);
//!   else the owner's `ValueError` (nothing fabricates an identity).
//! - `cortex_flatten_grid` `(B, 64, 64, 2)` and `design_matrix` `(B, n)` in the reference's dtype
//!   (float32, float64, complex64 or complex128; the imaginary part 0); their override tensors win; with no reference nothing is written.
//!   Grid values are `torch.linspace`'s (fused multiply-add), `(x, y)` per cell.
//! - `scanner_id` / `site_id`: int64 `(B,)`, `blake2b(str(label), 8) % 1000` per label of a list
//!   of length `B` (`scanner` or `vendor`; `site` or `site_id`), else 0.
//! - `field_strength`: float32 `(B,)` from a per-sample list, a number, or the default; absent
//!   when none of them exists.
//!
//! Pinned differences: a reference of another dtype (float16, bfloat16, integer, bool), a label that is not str, int, float, bool
//! or None, a text in a `field_strength` list, and a tensor under a label key are refused.
//! Equivalence: bitwise the owner's values. Peak memory: the grid, `B * 64 * 64 * 2` elements.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use super::sfc_keys_conformal::{Conformal, Plane};
use super::sfc_keys_values::{
    design_for, fill_f32, grid_for, number, served, stable_id, text_of, truthy,
};

const JACOBIAN_OVERRIDE: &str = "_conformal_jacobian_override";
const GRID_OVERRIDE: &str = "_cortex_flatten_grid_override";
const DESIGN_OVERRIDE: &str = "_design_matrix_override";

/// The owner's text, verbatim.
const NO_JACOBIAN: &str = "attach_conformal_jacobian has no real Jacobian to attach. It used to \
fabricate an identity (|phi'(z)| = 1), which weights the conformal data-consistency projection by \
1 and is therefore numerically the plain path — while satisfying the isinstance check that \
ConformalDiffusionReconStrategy raises on precisely to stop that (pitfall #16). Supply a \
precomputed Jacobian for the arm's trajectory under batch['_conformal_jacobian_override'] (no \
producer exists yet), or set data.expose.conformal_jacobian: false so the strategy's own \
fail-loud guard reports the gap instead.";

/// What the owner reads of a tensor: its dtype and leading dimension (`None` for a scalar).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub lead: Option<usize>,
    /// The last two dimensions of a tensor of three or more.
    pub hw: Option<(usize, usize)>,
}

impl TensorInfo {
    pub fn of(dtype: DType, shape: &[usize]) -> Self {
        let n = shape.len();
        Self {
            dtype,
            lead: shape.first().copied(),
            hw: (n >= 3).then(|| (shape[n - 2], shape[n - 1])),
        }
    }
}

/// A value under a key: a tensor, a plain value, or an object this stage cannot read.
pub enum Value<'a> {
    Tensor(TensorInfo),
    Plain(&'a Meta),
    Opaque,
}

/// The sample as the owner's `batch.get(key)` sees it.
pub trait View {
    fn get(&self, key: &str) -> Option<Value<'_>>;
}

impl View for Subject<'_> {
    fn get(&self, key: &str) -> Option<Value<'_>> {
        Some(match Subject::get(self, key)? {
            Entry::Array { data, bool } => Value::Tensor(TensorInfo::of(
                if *bool { DType::Bool } else { data.dtype() },
                data.shape(),
            )),
            Entry::Meta(m) => Value::Plain(m),
            Entry::Image(_) => Value::Opaque,
        })
    }
}

/// One key the stage writes.
pub enum Out {
    /// A new tensor; `on_ref` when the owner builds it on the reference's device.
    New(Array<'static>, bool),
    /// The tensor under this override key, assigned as is.
    Pass(&'static str),
}

/// One key before it is built: the three large ones as parameters (a device builds them itself),
/// the per-label ones as values.
pub enum Want {
    Jacobian(Plane),
    Grid { b: usize, dtype: DType },
    Design { b: usize, dtype: DType },
    Ids(Vec<i64>),
    Field(Vec<f32>),
    Pass(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SfcKeys {
    pub jacobian: bool,
    pub grid: bool,
    pub design: bool,
    pub scanner: bool,
    pub site: bool,
    pub field_strength: bool,
    pub field_default: Option<f64>,
    pub n_timepoints: usize,
    pub conformal: Option<Conformal>,
}

fn tensor(v: &dyn View, key: &str) -> Option<TensorInfo> {
    match v.get(key) {
        Some(Value::Tensor(t)) => Some(t),
        _ => None,
    }
}

fn reference(v: &dyn View) -> Option<TensorInfo> {
    ["image", "input", "target"]
        .iter()
        .find_map(|k| tensor(v, k))
}

fn batch_size(v: &dyn View) -> Result<usize> {
    let first = ["image", "input", "target", "kspace"]
        .iter()
        .find_map(|k| tensor(v, k));
    first.map_or(Ok(1), |t| {
        t.lead
            .ok_or_else(|| Error::Index("tuple index out of range".into()))
    })
}

fn plain<'a>(v: &'a dyn View, key: &str) -> Result<Option<&'a Meta>> {
    match v.get(key) {
        None => Ok(None),
        Some(Value::Plain(m)) => Ok(Some(m)),
        Some(_) => Err(Error::Type(format!(
            "{key:?} must be a plain value, not a tensor or an image"
        ))),
    }
}

fn unsupported_lead() -> Error {
    Error::Index("tuple index out of range".into())
}

fn label_ids(v: &dyn View, keys: [&str; 2], default: i64) -> Result<Vec<i64>> {
    let b = batch_size(v)?;
    let first = plain(v, keys[0])?;
    let labels = match first {
        Some(m) if truthy(m)? => Some(m),
        _ => plain(v, keys[1])?,
    };
    Ok(match labels {
        Some(Meta::List(l) | Meta::Tuple(l)) if l.len() == b => l
            .iter()
            .map(|m| text_of(m).map(|s| stable_id(&s)))
            .collect::<Result<_>>()?,
        _ => vec![default; b],
    })
}

impl SfcKeys {
    fn field(&self, v: &dyn View) -> Result<Option<Vec<f32>>> {
        if tensor(v, "field_strength").is_some() {
            return Ok(None);
        }
        let b = batch_size(v)?;
        match plain(v, "field_strength")? {
            Some(Meta::List(l) | Meta::Tuple(l)) if l.len() == b => l
                .iter()
                .map(|m| number(m).map(|x| x as f32))
                .collect::<Result<_>>()
                .map(Some),
            Some(m @ (Meta::Int(_) | Meta::Float(_) | Meta::Bool(_))) => {
                fill_f32(b, number(m)?).map(Some)
            }
            _ => self.field_default.map(|d| fill_f32(b, d)).transpose(),
        }
    }

    /// The keys to write, in order, and what each is; nothing is read twice or written here.
    pub fn want(&self, v: &dyn View) -> Result<Vec<(&'static str, Want)>> {
        let mut out = Vec::new();
        let refd = reference(v);
        if self.jacobian && tensor(v, "conformal_jacobian").is_none() {
            if tensor(v, JACOBIAN_OVERRIDE).is_some() {
                out.push(("conformal_jacobian", Want::Pass(JACOBIAN_OVERRIDE)));
            } else if let Some(c) = &self.conformal {
                out.push(("conformal_jacobian", Want::Jacobian(c.plane(refd)?)));
            } else {
                return Err(Error::Value(NO_JACOBIAN.into()));
            }
        }
        if self.grid {
            if tensor(v, GRID_OVERRIDE).is_some() {
                out.push(("cortex_flatten_grid", Want::Pass(GRID_OVERRIDE)));
            } else if let Some(r) = refd {
                let b = r.lead.ok_or_else(unsupported_lead)?;
                served("cortex_flatten_grid", r.dtype)?;
                out.push(("cortex_flatten_grid", Want::Grid { b, dtype: r.dtype }));
            }
        }
        if self.design {
            if tensor(v, DESIGN_OVERRIDE).is_some() {
                out.push(("design_matrix", Want::Pass(DESIGN_OVERRIDE)));
            } else if let Some(r) = refd {
                let b = r.lead.ok_or_else(unsupported_lead)?;
                served("design_matrix", r.dtype)?;
                out.push(("design_matrix", Want::Design { b, dtype: r.dtype }));
            }
        }
        if self.scanner && tensor(v, "scanner_id").is_none() {
            out.push((
                "scanner_id",
                Want::Ids(label_ids(v, ["scanner", "vendor"], 0)?),
            ));
        }
        if self.site && tensor(v, "site_id").is_none() {
            out.push(("site_id", Want::Ids(label_ids(v, ["site", "site_id"], 0)?)));
        }
        if self.field_strength
            && let Some(a) = self.field(v)?
        {
            out.push(("field_strength", Want::Field(a)));
        }
        Ok(out)
    }

    /// One wanted key materialised on the host.
    pub fn build_key(&self, w: Want) -> Result<Out> {
        let (a, on_ref) = match w {
            Want::Pass(from) => return Ok(Out::Pass(from)),
            Want::Jacobian(p) => (
                self.conformal
                    .as_ref()
                    .ok_or_else(|| Error::Value(NO_JACOBIAN.into()))?
                    .jacobian(p)?,
                true,
            ),
            Want::Grid { b, dtype } => (grid_for(b, dtype)?, true),
            Want::Design { b, dtype } => (design_for(b, self.n_timepoints, dtype)?, true),
            Want::Ids(ids) => (Array::owned(&[ids.len()], ids)?, false),
            Want::Field(f) => (Array::owned(&[f.len()], f)?, false),
        };
        Ok(Out::New(a, on_ref))
    }

    /// The keys to write, built on the host; `want` with each key materialised.
    pub fn attach(&self, v: &dyn View) -> Result<Vec<(&'static str, Out)>> {
        self.want(v)?
            .into_iter()
            .map(|(key, w)| Ok((key, self.build_key(w)?)))
            .collect()
    }
}

impl Stage for SfcKeys {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for (key, out) in self.attach(s)? {
            let entry = match out {
                Out::New(data, _) => Entry::Array { data, bool: false },
                Out::Pass(from) => s
                    .get(from)
                    .cloned()
                    .ok_or_else(|| Error::Key(from.into()))?,
            };
            s.insert(key.to_owned(), entry);
        }
        Ok(())
    }
}
