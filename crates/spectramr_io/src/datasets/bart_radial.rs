//! `BartKspaceDataset`'s radial route (`sampling` not `cartesian`) as the source
//! `bart_kspace_radial`: it reads and serves, and reconstructs nothing (data-layer ruling, section
//! 8.2). The recon is the row's heads: `NufftAdjointRecon` (golden-angle trajectory, the radial
//! density compensation, the adjoint per channel), `B0FromEcho` (the owner's `b0_map` under
//! `b0_from_echo`), then `CoilCombineTransform`'s `rss_image` over the coil of each group.
//!
//! One entry is one `(file, slice, repetition)` (owner ruling 2026-12-08: the owner reads the
//! whole file and cannot reduce those roles): the shell passes the two indices as entry meta
//! [`SLICE`] and [`REPETITION`] for each declared role, and only that block of the `.cfl` is read.
//! In canonical role order the block is `(lead..., readout, spoke)`, `lead` the declared roles
//! before `readout` with coil first; `kspace` is the owner's `_kspace_to_channels`,
//! `(2 L, readout, spoke, 1)` re/im channels. Handed to the heads as metadata: the image size
//! `[readout // 2, readout // 2]` ([`SIZE_KEY`]) and the `[coil, L / coil]` layout
//! ([`LAYOUT_KEY`]), both removed by the heads that read them.
//!
//! Refused: an entry index outside the header's size or absent for a declared role (or given for
//! an undeclared one), and a non-unit `phase` or `phase2` between `readout` and `spoke` (the
//! owner's `kspace` would then not be readout-major). Equivalence: `kspace` bitwise. No threads
//! beyond the canonical permute's. Peak memory: the block `8 L R S` bytes, its permuted copy and
//! the channel stack.

use super::super::core::cfl::Cfl;
use super::super::core::error::{Error, Result};
use super::super::core::reader::Reader;
use super::super::core::scoped_par;
use super::super::core::select::{Ax, Form, Selector};
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::bart::{canonical, parse_roles};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::{float_image, read_selected};
use std::path::Path;

/// The entry meta keys of the selected slice and repetition.
pub const SLICE: &str = "bart_slice";
pub const REPETITION: &str = "bart_repetition";
/// The metadata keys the source hands the heads.
pub const SIZE_KEY: &str = "bart_im_size";
pub const LAYOUT_KEY: &str = "bart_layout";

pub struct BartRadial {
    roles: Vec<(&'static str, usize)>,
    plan: PrecisionPlan,
}

/// The entry-selected roles and their meta keys.
const SELECTED: [(&str, &str); 2] = [("slice", SLICE), ("repetition", REPETITION)];

impl Family for BartRadial {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let roles = parse_roles(o)?;
        let has = |r: &str| roles.iter().any(|&(n, _)| n == r);
        if !has("readout") || !has("spoke") {
            return Err(Error::Value(
                "bart_kspace_radial: the radial recon reads the 'readout' and 'spoke' roles".into(),
            ));
        }
        Ok(BartRadial {
            roles,
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        self.item_threads(e, scoped_par::threads()?)
    }
}

fn whole() -> Selector {
    Selector {
        items: Vec::new(),
        form: Form::None,
        repr: "None".into(),
        key: None,
    }
}

impl BartRadial {
    fn dim(&self, role: &str) -> Option<usize> {
        self.roles
            .iter()
            .find(|&&(r, _)| r == role)
            .map(|&(_, d)| d)
    }

    /// The selector of entry `e`'s block over header `dims`, each index checked against them.
    fn selector(&self, e: &Entry, dims: &[usize]) -> Result<Selector> {
        let mut items = vec![Ax::Slice(None, None, None); dims.len()];
        for (role, key) in SELECTED {
            let given = e.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
            match (self.dim(role), given) {
                (None, None) => {}
                (Some(d), Some(Meta::Int(i))) => {
                    let n = dims.get(d).copied().unwrap_or(1);
                    if !usize::try_from(*i).is_ok_and(|i| i < n) {
                        return Err(Error::Value(format!(
                            "bart_kspace_radial {}: {role} index {i} is outside the header's \
                             {n} along BART dim {d}",
                            e.path
                        )));
                    }
                    if d < items.len() {
                        items[d] = Ax::Slice(Some(*i), Some(*i + 1), None);
                    }
                }
                (d, g) => {
                    return Err(Error::Value(format!(
                        "bart_kspace_radial {}: role {role:?} is {} but the entry gives {key} \
                         {g:?}",
                        e.path,
                        if d.is_some() {
                            "declared"
                        } else {
                            "not declared"
                        }
                    )));
                }
            }
        }
        Ok(Selector {
            items,
            form: Form::Tuple,
            repr: "radial block".into(),
            key: None,
        })
    }

    /// The item of entry `e` on exactly `t` threads.
    pub fn item_threads(&self, e: &Entry, t: usize) -> Result<Item> {
        let dims = Cfl::open(Path::new(&e.path), &whole())?.layout().shape;
        let block = read_selected::<Cfl>(&e.path, &self.selector(e, &dims)?)?
            .ok_or_else(|| Error::Key(format!("{}: no array", e.path)))?;
        let (k, shape) = canonical(&self.roles, &block, t)?;
        drop(block);
        let at = |r: &str| self.roles.iter().position(|&(n, _)| n == r);
        let (ro, sp) = match (at("readout"), at("spoke")) {
            (Some(ro), Some(sp)) => (ro, sp),
            _ => {
                return Err(Error::Value(
                    "bart_kspace_radial: no readout or spoke".into(),
                ));
            }
        };
        if let Some(r) = (ro + 1..sp).find(|&r| shape[r] != 1) {
            return Err(Error::Value(format!(
                "bart_kspace_radial: role {:?} of size {} lies between 'readout' and 'spoke'; \
                 the radial recon reads (readout, spoke) planes",
                self.roles[r].0, shape[r]
            )));
        }
        let (n_ro, n_sp) = (shape[ro], shape[sp]);
        let lead: usize = shape[..ro].iter().product();
        let coils = at("coil").map_or(1, |c| shape[c]);
        let groups = lead.checked_div(coils).unwrap_or(0);
        let mut ks = vec![0f32; 2 * k.len()];
        complex_to_channel_stacked(&k, &[lead, n_ro, n_sp], 0, &mut ks)?;
        drop(k);
        let side = i64::try_from((n_ro / 2).max(1))
            .map_err(|_| Error::Value(format!("bart_kspace_radial: readout {n_ro}")))?;
        let int = |v: usize| {
            i64::try_from(v).map_err(|_| Error::Value(format!("bart_kspace_radial: size {v}")))
        };
        let ks = Array::owned(&[2 * lead, n_ro, n_sp, 1], ks)?;
        let slots = vec![
            ("kspace".to_owned(), float_image(ks, &self.plan)?),
            (
                SIZE_KEY.to_owned(),
                Slot::Meta(Meta::List(vec![Meta::Int(side), Meta::Int(side)])),
            ),
            (
                LAYOUT_KEY.to_owned(),
                Slot::Meta(Meta::List(vec![
                    Meta::Int(int(coils)?),
                    Meta::Int(int(groups)?),
                ])),
            ),
        ];
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order: ["input", "target", "kspace"].map(str::to_owned).to_vec(),
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "tests_bart_radial.rs"]
pub mod tests;
