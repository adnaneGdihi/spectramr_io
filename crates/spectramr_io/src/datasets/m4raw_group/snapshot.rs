//! The loader's snapshot records of `M4RawRepetitionDataset` on its single route (`_load_item`),
//! under the owner's names and parameters, taken on the item path that serves the item:
//!
//! 1. `m4raw_repetitions`, from the family's item: `rep0..` every loaded repetition in load order
//!    (blocks of the served stack `SINGLE`), `coil_maps` (`sensitivity_complex`) or None; `files`
//!    (the loaded ones), `slice_index`, `input_repetition` and `target_repetition` (load indices,
//!    the latter None unless drawn), `coil_maps_source`.
//! 2. `m4raw_input_and_target` after `RepetitionTarget`: `input`, `target` (None under a stack:
//!    `n2n_pairing` and the split targets); `target_mode`, `registered`, `nex_shift_source` (false
//!    and None under a split target, which the owner never registers).
//! 3. `m4raw_coil_processing` after the coil head, under `coil_processing_mode: rss` only: `input`,
//!    `target` as served; `coil_processing_mode`.
//!
//! K-space is recorded `(C, H, W, S)` like the served images, so the central-plane view of a
//! record is a slice. The served stack is the same buffer the heads read; the records are copies.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::{Entry as Slot, Meta};
use super::super::index::Entry;
use super::super::specs_m4raw::SINGLE;
use super::super::trace::{Layout, Record, Trace, blocks, image, rows_last};
use super::options::Options;

/// An item's slots in the family's order.
type Slots<'s> = &'s [(String, Slot<'static>)];

const PAIR: &[(&str, &str)] = &[("input", "input"), ("target", "target")];

fn int(v: Option<usize>) -> Meta {
    v.map_or(Meta::None, |v| Meta::Int(v as i64))
}

/// The records of the item whose family slots are `slots` and maps `maps`: `n` repetitions read
/// from the `rep` links at `positions`, input `k` and drawn target `j`, shift `source`.
pub fn take(
    t: &mut Trace,
    (e, o): (&Entry, &Options),
    (slots, maps): (Slots<'_>, Slots<'_>),
    (positions, k, j): (&[usize], usize, Option<usize>),
    source: Option<&str>,
) -> Result<()> {
    let stack = match slots.iter().rev().find(|(name, _)| name == SINGLE) {
        Some((_, Slot::Image(img))) => img.data(),
        _ => return Err(Error::Key(format!("{SINGLE}: no served repetition stack"))),
    };
    let mut tensors = blocks(stack, positions.len())?
        .iter()
        .enumerate()
        .map(|(i, b)| Ok((format!("rep{i}"), Some(image(rows_last(b)?)?))))
        .collect::<Result<Vec<_>>>()?;
    let maps = maps.iter().find(|(name, _)| name == "sensitivity_complex");
    tensors.push(("coil_maps".into(), maps.map(|(_, m)| m.clone())));
    let links: Vec<&String> = e
        .links
        .iter()
        .filter(|(r, _)| r == "rep")
        .map(|(_, p)| p)
        .collect();
    let files = positions
        .iter()
        .map(|&p| Meta::Str(links[p].clone()))
        .collect();
    let stamp = |name: &str| {
        e.meta
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    };
    t.record(Record {
        name: "m4raw_repetitions",
        tensors,
        params: vec![
            ("files".into(), Meta::List(files)),
            ("slice_index".into(), e.slice.map_or(Meta::None, Meta::Int)),
            ("input_repetition".into(), Meta::Int(k as i64)),
            ("target_repetition".into(), int(j)),
            (
                "coil_maps_source".into(),
                stamp("coil_maps_source").unwrap_or(Meta::None),
            ),
        ],
    });
    let source = source.filter(|_| !o.target.is_split());
    let params = vec![
        ("target_mode".into(), Meta::Str(o.target.name().into())),
        ("registered".into(), Meta::Bool(source.is_some())),
        (
            "nex_shift_source".into(),
            source.map_or(Meta::None, |s| Meta::Str(s.into())),
        ),
    ];
    t.after(
        "RepetitionTarget",
        "m4raw_input_and_target",
        PAIR,
        Layout::Rows,
        params,
    );
    if o.rss {
        let params = vec![("coil_processing_mode".into(), Meta::Str("rss".into()))];
        t.after(
            "CoilCombineTransform",
            "m4raw_coil_processing",
            PAIR,
            Layout::Served,
            params,
        );
    }
    Ok(())
}
