//! `Stage` and `Chain`: the stock operations as Rust stages over `sample::Subject`, and the
//! Compose/OneOf tree that runs them (SPEC-DATA-PLANE-001 §5–6).
//!
//! A stage owns one operation's whole call: its parameter draws, image selection (include,
//! exclude, intensity-only), the voxel work and, for a random operation, the history record of
//! its deterministic twin. The probability gate and a deterministic operation's own record are
//! the node's (`chain`). Python's `Transform` classes are argument parsing over these stages.
//!
//! Randomness ([`StageCtx`]): draw `k` of operation `op` on a sample reads the Philox stream
//! seeded by `derive_seed(root, "data_sample", ["plane|<pass>|<sample>|<op>|<k>"])`, `k` the
//! subject's draw counter, which every draw advances, as `spectramr.data.plane.draws` keys it.
//! Peak memory: the stages' own (one output per image at a time); the context holds only keys.

pub mod artifacts;
mod artifacts_spec;
pub mod centred_fit;
pub mod chain;
pub mod concat_role;
pub mod contrast_views;
pub mod crop_pad;
pub mod filters;
pub mod flip;
pub mod gamma_bias;
pub mod intensity;
pub mod normalize_spec;
pub mod resample;
pub mod resample_spec;
pub mod source_scale;
pub mod spatial_spec;
pub mod warp;
pub mod warp_spec;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_centred_fit;
#[cfg(test)]
mod tests_source_heads;
#[cfg(test)]
mod tests_tokens;

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::super::rng::{DrawId, Item, Stream};
use super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::sample::pyrepr;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};

pub use super::super::rng::scope::{DrawKey, DrawScope, Missing};
pub use super::super::sample::args::PerImage;
pub use chain::{Gate, Host, Node};

/// One operation on a subject.
pub trait Stage: Send + Sync {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()>;
    /// The shifts this stage keeps, for its source to consult read-only; none by default.
    fn known_shifts(&self) -> Option<super::super::sample::repetition::Known> {
        None
    }
}

/// A stage built from its declared options: the table row takes `SPEC` and `build`, so the
/// options a stage serves are declared where it is built.
pub trait StageSpec: Stage + Sized {
    const SPEC: Spec;
    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal>;
}

/// The options every selecting stage reads besides its own.
pub const SELECT_OPTIONS: [Opt; 2] = [
    Opt::required("include", Ty::Maybe(&Ty::Texts)),
    Opt::required("exclude", Ty::Maybe(&Ty::Texts)),
];

/// `include` and `exclude` of a stage's options.
pub fn select_of(a: &Args<'_>) -> std::result::Result<Select, Refusal> {
    let own = |l: Option<Vec<&str>>| l.map(|v| v.into_iter().map(str::to_owned).collect());
    Ok(Select {
        include: own(a.maybe_texts("include")?),
        exclude: own(a.maybe_texts("exclude")?),
    })
}

/// A warning a stage raises, emitted by the binding once the GIL is held.
#[derive(Clone, Debug)]
pub struct Warning {
    pub message: String,
}

pub struct StageCtx {
    pub scope: DrawScope,
    pub threads: usize,
    pub warnings: Vec<Warning>,
    /// For each history entry a node adds, the id of that node (the binding's argument source).
    pub owners: Vec<u32>,
}

// The scope's key, counter and seed methods read through the context unchanged.
impl std::ops::Deref for StageCtx {
    type Target = DrawScope;
    fn deref(&self) -> &DrawScope {
        &self.scope
    }
}

impl std::ops::DerefMut for StageCtx {
    fn deref_mut(&mut self) -> &mut DrawScope {
        &mut self.scope
    }
}

impl StageCtx {
    pub fn new(key: std::result::Result<DrawKey, Missing>, draws: u64, threads: usize) -> Self {
        StageCtx {
            scope: DrawScope::new(key, draws),
            threads,
            warnings: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// `per_sample_seed.per_sample_generator(subject, op, run_seed=run_seed, salt=salt)`'s
    /// stream: seeded by `derive_seed(run_seed, "data_sample", ["<op>|<file_id>|<slice>|<salt>"])`,
    /// so a sample draws the same on every pass, worker and resume. Raises the owner's error when
    /// the subject has no `file_id`, and when `run_seed` is `None`. The Philox stream replaces
    /// torch's generator: the seed is the owner's, the draws are not (parity injects them).
    pub fn per_sample_stream(
        s: &Subject<'_>,
        op: &str,
        run_seed: Option<i64>,
        salt: Option<&str>,
    ) -> Result<Stream> {
        Self::per_sample_stream_of_entries(
            (s.get("file_id"), s.get("slice_index")),
            op,
            run_seed,
            salt,
            || pyrepr::list(&s.sorted_keys()),
        )
    }

    /// [`Self::per_sample_stream`] from the item's `file_id` and `slice_index` entries (a device
    /// description reads them from the item's host metadata); `keys` lists the item's keys for
    /// the missing-`file_id` text.
    pub fn per_sample_stream_of_entries(
        (file_id, slice_index): (Option<&Entry<'_>>, Option<&Entry<'_>>),
        op: &str,
        run_seed: Option<i64>,
        salt: Option<&str>,
        keys: impl FnOnce() -> String,
    ) -> Result<Stream> {
        let fid = sample_key(file_id, op)?
            .filter(|f| !f.is_empty())
            .ok_or_else(|| {
                Error::Value(format!(
                    "{op} draws its randomness per sample from `file_id` so that validation is \
                     repeatable, and this subject carries none (keys: {}). The dataset must set \
                     subject['file_id'].",
                    keys()
                ))
            })?;
        let slice = sample_key(slice_index, op)?.unwrap_or_else(|| "None".into());
        keyed_stream(op, &fid, &slice, run_seed, salt)
    }

    /// [`Self::per_sample_stream`] from a device batch item's host values (`file_id`,
    /// `slice_index`), for a backend that draws the same stream without a Subject.
    pub fn per_sample_stream_of(
        file_id: Option<&Meta>,
        slice_index: Option<&Meta>,
        op: &str,
        run_seed: Option<i64>,
        salt: Option<&str>,
    ) -> Result<Stream> {
        let key = |m: Option<&Meta>| -> Result<Option<String>> {
            Ok(match m {
                None | Some(Meta::None) => None,
                Some(Meta::Str(s)) => Some(s.clone()),
                Some(Meta::Int(v)) => Some(v.to_string()),
                Some(_) => return Err(Error::Type(format!("{op} keys must be str or int"))),
            })
        };
        let fid = key(file_id)?.filter(|f| !f.is_empty()).ok_or_else(|| {
            Error::Value(format!(
                "{op} draws its randomness per sample from `file_id` so that validation is \
                 repeatable, and this batch item carries none. Pass file_id in the batch or meta."
            ))
        })?;
        let slice = key(slice_index)?.unwrap_or_else(|| "None".into());
        keyed_stream(op, &fid, &slice, run_seed, salt)
    }
}

fn keyed_stream(
    op: &str,
    fid: &str,
    slice: &str,
    run_seed: Option<i64>,
    salt: Option<&str>,
) -> Result<Stream> {
    let id = DrawId::PerSample {
        op,
        file_id: fid,
        slice,
        salt: salt.unwrap_or("None"),
    };
    let root = run_seed.ok_or_else(|| {
        Error::Value(format!(
            "{op} draws its randomness per sample and its `run_seed` is None; pass the root of \
             the run's SeedPlan `data_sample` stream."
        ))
    })?;
    id.stream(Item::Int(i128::from(root)))
}

/// A `file_id` / `slice_index` entry as the owner's `str(...)` prints it; `None` when absent.
fn sample_key(e: Option<&Entry<'_>>, op: &str) -> Result<Option<String>> {
    Ok(match e {
        None | Some(Entry::Meta(Meta::None)) => None,
        Some(Entry::Meta(Meta::Str(s))) => Some(s.clone()),
        Some(Entry::Meta(Meta::Int(v))) => Some(v.to_string()),
        Some(Entry::Array { data, .. }) if data.dtype() == DType::I64 && !data.is_empty() => {
            Some(data.view::<i64>()?[0].to_string())
        }
        Some(_) => return Err(Error::Type(format!("{op} keys must be str or int"))),
    })
}

/// `include`/`exclude` of a transform, as `SubjectCore.get_images` filters by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Select {
    pub include: Option<Vec<String>>,
    pub exclude: Option<Vec<String>>,
}

impl Select {
    /// The selected image names in insertion order; `intensity_only` keeps scalar images.
    pub fn names(&self, s: &Subject<'_>, intensity_only: bool) -> Vec<String> {
        s.images(intensity_only)
            .into_iter()
            .filter(|(n, _)| self.has(n))
            .map(|(n, _)| n.to_owned())
            .collect()
    }

    /// Whether image `name` is selected: in `include` when given, and not in `exclude`.
    pub fn has(&self, name: &str) -> bool {
        let lists = |l: &Option<Vec<String>>| l.as_ref().map(|v| v.iter().any(|x| x == name));
        lists(&self.include) != Some(false) && lists(&self.exclude) != Some(true)
    }
}

/// `(name, value)` pairs of one value per image name, as a history `Map`.
pub fn per_image<T>(names: &[String], values: &[T], f: impl Fn(&T) -> Meta) -> Meta {
    Meta::Map(names.iter().cloned().zip(values.iter().map(f)).collect())
}

/// Replace image `name`'s data with a stage's output, which keeps its own dtype.
pub fn put(
    s: &mut Subject<'_>,
    name: &str,
    data: super::super::sample::Array<'static>,
) -> Result<()> {
    s.image_mut(name)?.replace_data(data)
}

/// [`put`] for an output the op computed without a per-lane final write of its own (a library
/// FFT, a reduction's broadcast): its NaNs are made canonical in one pass first.
pub fn put_computed(
    s: &mut Subject<'_>,
    name: &str,
    mut data: super::super::sample::Array<'static>,
) -> Result<()> {
    data.canonical_nan();
    put(s, name, data)
}

/// A new image-domain entry of `kind` holding `data`, with `like`'s affine.
pub fn image_like(
    data: super::super::sample::Array<'static>,
    like: &Image<'_>,
    kind: Kind,
) -> Result<Entry<'static>> {
    Ok(Entry::Image(Image::new(
        data,
        Some(*like.affine()),
        kind,
        Domain::Image,
    )?))
}

/// Image `name`'s bool mask (its bytes) among `masks`, which must have the image's shape.
pub fn mask_of<'m>(
    masks: &'m Option<Vec<(String, super::super::sample::Array<'static>)>>,
    name: &str,
    shape: &[usize],
) -> Result<Option<&'m [u8]>> {
    let Some(m) = masks else { return Ok(None) };
    let m = &m
        .iter()
        .find(|(k, _)| k == name)
        .ok_or_else(|| Error::Key(name.to_owned()))?
        .1;
    if m.itemsize() != 1 || m.shape() != shape {
        return Err(Error::Value(
            "the mask must be a bool tensor of the image's shape".into(),
        ));
    }
    Ok(Some(m.bytes()))
}

pub fn is_scalar(i: &Image<'_>) -> bool {
    i.kind == Kind::Scalar
}
