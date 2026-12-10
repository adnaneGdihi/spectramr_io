//! The storage layout of each file an entry reads, derived once at index build from the file
//! header (no samples read), so the plan can estimate what a pass decodes (`plan::read_plan`).
//! Each entry gets one derived value under [`LAYOUT_KEY`]: a list with one record per linked
//! file of the given roles, `(path, element bytes, filtered, shape, chunk dims or None)`, or
//! `None` for a file whose header cannot be read (its item raises on read, as before).
//! Peak memory: one record per distinct file plus one small list per entry.

use super::super::core::error::Result;
use super::super::core::hdf5::{self, Layout};
use super::super::core::scoped_par::{map_runs, unpinned};
use super::super::sample::Meta;
use super::index::Entry;
use std::collections::{HashMap, HashSet};

pub const LAYOUT_KEY: &str = "read_layout";

fn ints(v: &[u64]) -> Meta {
    Meta::List(v.iter().map(|&x| Meta::Int(x as i64)).collect())
}

/// Dataset `key` of `path` as a layout record, `Meta::None` when it cannot be opened.
fn record(path: &str, key: &str) -> Meta {
    let Ok(open) = hdf5::open(path) else {
        return Meta::None;
    };
    let Ok(plan) = open.plan(path, Some(key)) else {
        return Meta::None;
    };
    let chunks = match &plan.layout {
        Layout::Chunked { dims, .. } => ints(dims),
        _ => Meta::None,
    };
    Meta::Tuple(vec![
        Meta::Str(path.to_owned()),
        Meta::Int(plan.elem.size() as i64),
        Meta::Bool(!plan.filters.is_empty()),
        ints(&plan.shape),
        chunks,
    ])
}

/// Appends to every entry the layout of dataset `key` in each file it links under `roles`. Each
/// distinct file's header is read once, the files in parallel (`unpinned`, as `derive_each`).
pub fn derive_layouts(entries: &mut [Entry], roles: &[&str], key: &str) -> Result<()> {
    let linked = |e: &Entry| -> Vec<String> {
        e.links
            .iter()
            .filter(|(r, _)| roles.contains(&r.as_str()))
            .map(|(_, p)| p.clone())
            .collect()
    };
    let mut seen = HashSet::new();
    let paths: Vec<String> = entries
        .iter()
        .flat_map(linked)
        .filter(|p| seen.insert(p.clone()))
        .collect();
    let got: Vec<Meta> = map_runs(&paths, unpinned()?, |run| {
        run.iter().map(|p| record(p, key)).collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    let by: HashMap<&str, &Meta> = paths.iter().map(String::as_str).zip(&got).collect();
    for e in entries.iter_mut() {
        let recs = linked(e).iter().map(|p| by[p.as_str()].clone()).collect();
        e.derived.push((LAYOUT_KEY.to_owned(), Meta::List(recs)));
    }
    Ok(())
}
