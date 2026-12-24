//! What a device chain needs of a stage before any voxel exists: how its device body is called
//! ([`Planned`]), the draws of one item ([`Drawn`]) and the metadata it publishes on the host
//! ([`Published`]). An [`ItemDesc`] holds shapes, kinds and affines and no voxels, so a draw that
//! depended on data would not compile. `Stage::apply` takes its draws from the same functions.
//! Peak memory: the drawn parameters.

use super::super::super::core::error::Result;
use super::super::super::core::geometry::Affine;
use super::super::super::sample::subject::{Meta, Subject, consistent_values};
use super::super::super::sample::{Image, Kind};
use super::{Select, Stage, StageCtx};

/// An image without its voxels.
#[derive(Clone, Copy, Debug)]
pub struct ImageDesc<'a> {
    pub name: &'a str,
    /// `(C, X, Y, Z)`.
    pub shape: [usize; 4],
    pub kind: Kind,
    pub affine: &'a Affine,
    /// Equal for images that share one buffer.
    pub buffer: Option<usize>,
}

impl<'a> ImageDesc<'a> {
    pub fn of(name: &'a str, i: &'a Image<'_>) -> Self {
        ImageDesc {
            name,
            shape: i.shape(),
            kind: i.kind,
            affine: i.affine(),
            buffer: i.data().share_key(),
        }
    }

    /// `(X, Y, Z)`.
    pub fn size(&self) -> [usize; 3] {
        [self.shape[1], self.shape[2], self.shape[3]]
    }

    pub fn is_2d(&self) -> bool {
        self.shape[3] == 1
    }

    pub fn spacing(&self) -> [f64; 3] {
        super::super::super::sample::geometry::spacing(self.affine)
    }
}

/// The images of one item, in the subject's order.
#[derive(Clone, Debug, Default)]
pub struct ItemDesc<'a>(pub Vec<ImageDesc<'a>>);

impl<'a> ItemDesc<'a> {
    pub fn of(s: &'a Subject<'_>) -> Self {
        let images = s.images(false);
        ItemDesc(images.iter().map(|(n, i)| ImageDesc::of(n, i)).collect())
    }

    pub fn image(&self, name: &str) -> Option<&ImageDesc<'a>> {
        self.0.iter().find(|i| i.name == name)
    }

    /// The host's refusal of images that differ in spatial shape (`Subject::spatial_shape`).
    pub fn check_shape(&self) -> Result<()> {
        let shape = |i: &ImageDesc<'a>| i.shape[1..].iter().map(|&n| n as f64).collect();
        let v: Vec<(&str, Vec<f64>)> = self.0.iter().map(|i| (i.name, shape(i))).collect();
        consistent_values("spatial_shape", &v)
    }

    /// The images `select` keeps, as [`Select::names`] lists them.
    pub fn selected(&self, select: &Select, intensity_only: bool) -> Vec<ImageDesc<'a>> {
        (self.0.iter())
            .filter(|i| (!intensity_only || i.kind == Kind::Scalar) && select.has(i.name))
            .copied()
            .collect()
    }

    /// [`Self::selected`]'s names.
    pub fn names(&self, select: &Select, intensity_only: bool) -> Vec<String> {
        (self.selected(select, intensity_only).iter())
            .map(|i| i.name.to_owned())
            .collect()
    }
}

/// An image's `affine` as the device calls that sample in its geometry take it.
pub fn affine_option(a: &Affine) -> (String, Meta) {
    let affine = Meta::Floats {
        shape: vec![4, 4],
        values: a.iter().flatten().copied().collect(),
        f32: false,
    };
    ("affine".into(), affine)
}

/// The affine a host chain leaves for one a stage computed: an equal one keeps the image's bytes
/// (-0.0 against 0.0), as the lift's write-back does.
pub fn landed(new: Affine, old: &Affine) -> Affine {
    if new == *old { *old } else { new }
}

/// How a device chain runs a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Planned {
    /// One device call on the batch. A stage that draws here keys its stream by the item's
    /// `file_id` and slice, which the device description reads itself.
    Batch,
    /// One device call per image of [`Stage::images`].
    PerImage,
    /// [`Stage::draw`] says what to call.
    Draws,
    /// No device work: the stage moves no voxel.
    Host,
    /// A device chain refuses the stage by name, for this reason.
    Refused(&'static str),
}

/// Stage options, by name.
pub type Options = Vec<(String, Meta)>;

/// What a stage drew for one item from its counter-keyed streams.
#[derive(Clone, Debug, PartialEq)]
pub enum Drawn {
    /// The stage leaves this item unchanged.
    Skip,
    /// One device call on the batch, with no draw.
    Whole,
    /// The key of the one stream the device body reads.
    Seed(u64),
    /// A stream key, and the metadata its draw already decides.
    Placed(u64, Published),
    /// One stream key per image.
    Seeds(Vec<(String, u64)>),
    /// Per image, options beside the stage's own, and a stream key.
    Images(Vec<(String, Options, Option<u64>)>),
    /// The deterministic twin `name` and, per image, its options.
    Twin {
        name: &'static str,
        images: Vec<(String, Options)>,
    },
}

/// The host metadata a stage publishes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Published {
    /// The new affine of each image it names.
    pub affines: Vec<(String, Affine)>,
    pub entries: Vec<(String, Meta)>,
}

/// A random stage's deterministic twin for one item.
pub struct Twin<T> {
    pub name: &'static str,
    pub stage: T,
    pub images: Vec<String>,
    /// What the draws decided, as the history records it.
    pub drawn: Options,
    /// The twin's other required options.
    pub fixed: Options,
}

impl<T: Stage> Twin<T> {
    /// The host side: run the twin and, when `record`, append its history entry.
    pub fn run(self, record: bool, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        self.stage.apply(s, ctx)?;
        if record {
            s.add_stage(self.name, self.drawn);
        }
        Ok(())
    }

    /// The device side: the options of each image's call.
    pub fn call(self, item: &ItemDesc<'_>) -> Drawn {
        let base = [self.drawn, self.fixed].concat();
        let options = |name: &String| {
            let own = item.image(name).map(|i| self.stage.image_options(i));
            [base.clone(), own.unwrap_or_default()].concat()
        };
        let images = self.images.iter().map(|n| (n.clone(), options(n)));
        Drawn::Twin {
            name: self.name,
            images: images.collect(),
        }
    }
}

/// [`Stage::draw`] of a stage whose twin is `twin` (`None`: no image is selected).
pub fn twin_call<T: Stage>(twin: Option<Twin<T>>, item: &ItemDesc<'_>) -> Drawn {
    twin.map_or(Drawn::Skip, |t| t.call(item))
}
