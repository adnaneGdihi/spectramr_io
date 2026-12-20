//! The one spelling of a draw's key. A draw is the stream `(root, name, items)` of `derive_seed`;
//! every shape the plane keys is a [`DrawId`], so no other file writes a token or calls the
//! derivation, and `tests_tokens.rs` pins each spelling against literals.
//!
//! The `data_sample` shapes take one string token:
//! - `PerDraw`: `plane|<pass>|<sample>|<op>|<k>`, the subject's `k`-th draw of `op` (or `s<n>`)
//! - `PerRun`: `plane|run|<op>|<tag>`, fixed for the run (the root alone)
//! - `PerInstance`: `plane|run|<op>|<tag>|<instance>`, fixed for the run, one per instance
//! - `PerSample`: `<op>|<file_id>|<slice>|<salt>`, the same on every pass, worker and resume
//! - `Role`: `plane|role|<role>`, the root a loader of a role gives its samples
//! - `PdeSample`: `pde_synthetic|<problem>|<split>|<idx>`, the seed of one synthetic PDE item
//!
//! The others name a stream of their own.

use super::super::core::error::Result;
use super::seed::{Item, derive_seed};
use super::stream::Stream;

/// The key of one draw, by what it is keyed on.
#[derive(Clone, Copy, Debug)]
pub enum DrawId<'a> {
    PerDraw {
        pass: i64,
        sample: &'a str,
        op: &'a str,
        k: &'a str,
    },
    PerRun {
        op: &'a str,
        tag: &'a str,
    },
    PerInstance {
        op: &'a str,
        tag: &'a str,
        instance: &'a str,
    },
    PerSample {
        op: &'a str,
        file_id: &'a str,
        slice: &'a str,
        salt: &'a str,
    },
    Role {
        role: &'a str,
    },
    RepMask {
        file_id: &'a str,
        slice: i64,
        tag: &'a str,
    },
    Axis {
        scope: &'a str,
    },
    TwinStage {
        stage: &'a str,
    },
    PdeNoise {
        family: &'a str,
    },
    /// `pde_synthetic|<problem>|<split>|<idx>`: the seed of one synthetic PDE item.
    PdeSample {
        problem: &'a str,
        split: &'a str,
        idx: u64,
    },
    Lesion,
    Marker,
}

/// One scope item of a rendered key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Int(i128),
    Str(String),
}

impl Piece {
    fn item(&self) -> Item<'_> {
        match self {
            Piece::Int(v) => Item::Int(*v),
            Piece::Str(s) => Item::Str(s),
        }
    }
}

/// A draw's stream name and scope items, as `derive_seed` takes them after the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub name: &'static str,
    pub items: Vec<Piece>,
}

fn token(t: String) -> Rendered {
    Rendered {
        name: "data_sample",
        items: vec![Piece::Str(t)],
    }
}

fn text(s: &str) -> Piece {
    Piece::Str(s.to_owned())
}

impl DrawId<'_> {
    pub fn render(&self) -> Rendered {
        let own = |name, items| Rendered { name, items };
        match *self {
            DrawId::PerDraw {
                pass,
                sample,
                op,
                k,
            } => token(format!("plane|{pass}|{sample}|{op}|{k}")),
            DrawId::PerRun { op, tag } => token(format!("plane|run|{op}|{tag}")),
            DrawId::PerInstance { op, tag, instance } => {
                token(format!("plane|run|{op}|{tag}|{instance}"))
            }
            DrawId::PerSample {
                op,
                file_id,
                slice,
                salt,
            } => token(format!("{op}|{file_id}|{slice}|{salt}")),
            DrawId::Role { role } => token(format!("plane|role|{role}")),
            DrawId::RepMask {
                file_id,
                slice,
                tag,
            } => own(
                "complementary_rep_masking",
                vec![text(file_id), Piece::Int(slice.into()), text(tag)],
            ),
            DrawId::Axis { scope } => own("degradation_axis", vec![text(scope)]),
            DrawId::TwinStage { stage } => own("twin_stage", vec![text(stage)]),
            DrawId::PdeNoise { family } => own("pde_synthetic", vec![text(family)]),
            DrawId::PdeSample {
                problem,
                split,
                idx,
            } => token(format!("pde_synthetic|{problem}|{split}|{idx}")),
            DrawId::Lesion => own("synthetic_lesion", vec![]),
            DrawId::Marker => own("synthetic_marker", vec![]),
        }
    }

    /// The 63-bit seed of this draw under `root`.
    pub fn seed(&self, root: Item<'_>) -> Result<u64> {
        let r = self.render();
        let items: Vec<Item<'_>> = r.items.iter().map(Piece::item).collect();
        derive_seed(root, r.name, &items)
    }

    pub fn stream(&self, root: Item<'_>) -> Result<Stream> {
        Ok(Stream::from_seed(self.seed(root)?))
    }
}
