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
pub mod chain;
pub mod crop_pad;
pub mod filters;
pub mod flip;
pub mod gamma_bias;
pub mod intensity;
pub mod resample;
pub mod warp;

#[cfg(test)]
mod tests;

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::rng::{Item, Stream, derive_seed};
use super::super::sample::pyrepr;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};

pub use chain::{Gate, Host, Node};

/// One operation on a subject.
pub trait Stage: Send + Sync {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()>;
}

/// Where a sample's draws come from: a root seed (decimal, any size), the pass and the sample.
#[derive(Clone, Debug)]
pub struct DrawKey {
    pub root: String,
    pub pass: i64,
    pub sample: String,
}

/// Why no draw is possible: no scope is open, or the scope gives no seed and no plan exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    Scope,
    Root,
}

/// A warning a stage raises, emitted by the binding once the GIL is held.
#[derive(Clone, Debug)]
pub struct Warning {
    pub message: String,
}

pub struct StageCtx {
    pub key: std::result::Result<DrawKey, Missing>,
    /// The subject's draw counter: the index of its next draw.
    pub draws: u64,
    pub threads: usize,
    pub warnings: Vec<Warning>,
    /// For each history entry a node adds, the id of that node (the binding's argument source).
    pub owners: Vec<u32>,
}

impl StageCtx {
    pub fn new(key: std::result::Result<DrawKey, Missing>, draws: u64, threads: usize) -> Self {
        StageCtx {
            key,
            draws,
            threads,
            warnings: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// The seed of the next draw of `op` (`draws.stream_seed`, with its two refusals).
    pub fn seed(&mut self, op: &str) -> Result<u64> {
        self.open(op)?;
        let k = self.draws;
        self.draws += 1;
        self.seed_of(op, &k.to_string())
    }

    /// The stream of `op`'s draw `tag` fixed for the run (the root alone: every sample, pass and
    /// worker reads the same), for a parameter the owner draws once per instance.
    pub fn run_stream(&self, op: &str, tag: &str) -> Result<Stream> {
        self.open(op)?;
        let token = format!("plane|run|{op}|{tag}");
        let root = &self.key_of(op)?.root;
        let seed = derive_seed(Item::Dec(root), "data_sample", &[Item::Str(&token)])?;
        Ok(Stream::from_seed(seed))
    }

    /// `per_sample_seed.per_sample_generator(subject, op, run_seed=run_seed, salt=salt)`'s
    /// stream: seeded by `derive_seed(run_seed or 0, "data_sample", ["<op>|<file_id>|<slice>|<salt>"])`,
    /// so a sample draws the same on every pass, worker and resume. Raises the owner's error when
    /// the subject has no `file_id`. The Philox stream replaces torch's generator: the seed is the
    /// owner's, the draws are not (parity injects them).
    pub fn per_sample_stream(
        s: &Subject<'_>,
        op: &str,
        run_seed: Option<i64>,
        salt: Option<&str>,
    ) -> Result<Stream> {
        let fid = sample_key(s.get("file_id"), op)?
            .filter(|f| !f.is_empty())
            .ok_or_else(|| {
                Error::Value(format!(
                    "{op} draws its randomness per sample from `file_id` so that validation is \
                     repeatable, and this subject carries none (keys: {}). The dataset must set \
                     subject['file_id'].",
                    pyrepr::list(&s.sorted_keys())
                ))
            })?;
        let slice = sample_key(s.get("slice_index"), op)?.unwrap_or_else(|| "None".into());
        let token = format!("{op}|{fid}|{slice}|{}", salt.unwrap_or("None"));
        let root = i128::from(run_seed.unwrap_or(0));
        let seed = derive_seed(Item::Int(root), "data_sample", &[Item::Str(&token)])?;
        Ok(Stream::from_seed(seed))
    }

    pub fn open(&self, op: &str) -> Result<()> {
        if matches!(self.key, Err(Missing::Scope)) {
            return Err(Error::Runtime(format!(
                "{op} draws random parameters and no spectramr.data.plane.draw_scope is active; \
                 the plane never draws from an unseeded or global generator. Open \
                 draw_scope(sample, pass_index=..., seed=...) around the call (the loader opens \
                 one per sample)."
            )));
        }
        Ok(())
    }

    fn key_of(&self, op: &str) -> Result<&DrawKey> {
        self.key.as_ref().map_err(|_| {
            Error::Runtime(format!(
                "{op} draws random parameters, the draw scope gives no seed and no SeedPlan is \
                 installed (seed_and_check_health installs one per run)"
            ))
        })
    }

    /// The seed of draw `k` of `op` in this key's scope (`k` is the subject's counter, or
    /// `s<n>` for the scope's own `n`-th draw when there is no subject).
    pub fn seed_of(&self, op: &str, k: &str) -> Result<u64> {
        let key = self.key_of(op)?;
        let token = format!("plane|{}|{}|{op}|{k}", key.pass, key.sample);
        derive_seed(Item::Dec(&key.root), "data_sample", &[Item::Str(&token)])
    }

    pub fn stream(&mut self, op: &str) -> Result<Stream> {
        Ok(Stream::from_seed(self.seed(op)?))
    }

    /// `n` uniforms in `[low, high)` from one stream (`draws.uniform`).
    pub fn uniform(&mut self, op: &str, n: usize, low: f64, high: f64) -> Result<Vec<f64>> {
        let mut out = vec![0.0; n];
        self.stream(op)?.fill_uniform_f64(0, &mut out)?;
        Ok(out.into_iter().map(|u| low + (high - low) * u).collect())
    }

    /// `n` integers uniform in `[0, bound)` from one stream (`draws.below`).
    pub fn below(&mut self, op: &str, bound: u64, n: usize) -> Result<Vec<u64>> {
        let mut out = vec![0; n];
        self.stream(op)?.fill_below(bound, 0, &mut out)?;
        Ok(out)
    }

    /// One index drawn with probability proportional to `weights` (`draws.choose`).
    pub fn choose(&mut self, op: &str, weights: &[f64]) -> Result<usize> {
        let mut out = [0u64; 1];
        self.stream(op)?
            .sample_weighted_into(0, weights, &mut out)?;
        Ok(out[0] as usize)
    }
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
#[derive(Clone, Debug, Default)]
pub struct Select {
    pub include: Option<Vec<String>>,
    pub exclude: Option<Vec<String>>,
}

impl Select {
    /// The selected image names in insertion order; `intensity_only` keeps scalar images.
    pub fn names(&self, s: &Subject<'_>, intensity_only: bool) -> Vec<String> {
        let has = |l: &Option<Vec<String>>, n: &str| l.as_ref().map(|v| v.iter().any(|x| x == n));
        s.images(intensity_only)
            .into_iter()
            .filter(|(n, _)| {
                has(&self.include, n) != Some(false) && has(&self.exclude, n) != Some(true)
            })
            .map(|(n, _)| n.to_owned())
            .collect()
    }
}

/// A parameter given once for every image or per image name (`IntensityTransform.get_parameter`).
#[derive(Clone, Debug)]
pub enum PerImage<T> {
    All(T),
    By(Vec<(String, T)>),
}

impl<T: Clone> PerImage<T> {
    /// The value for image `name`; a missing name is the KeyError the owner's dict lookup raises.
    pub fn get(&self, name: &str) -> Result<T> {
        match self {
            PerImage::All(v) => Ok(v.clone()),
            PerImage::By(m) => m
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| Error::Key(name.to_owned())),
        }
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
