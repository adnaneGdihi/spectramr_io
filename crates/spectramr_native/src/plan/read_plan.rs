//! The read plan of a dataset index: what one pass decodes per item against what it uses, from the
//! layouts the family derived at build (`datasets::read_layout`), and the working set a shuffled
//! pass must keep decoded to reuse a chunk. Only a filtered chunk the selection uses partly enters
//! the reader cache (`core::hdf5_data`), so only those count toward the working set.
//!
//! `check` refuses a shuffled pass whose over-read exceeds the declared maximum while the cache
//! budget is below the working set: each item then decodes whole chunk rows that are evicted
//! before reuse. Measured on M4Raw column chunks `(18, 4, 256, 1)`, an 18x over-read: 152.9 ms per
//! item shuffled under 512 MiB against 27.7 ms sequential, and 34.5 to 35.0 ms shuffled with no
//! cache once the files hold one chunk per slice (1.0x).

use super::super::datasets::index::{Entry, Index};
use super::super::datasets::read_layout::LAYOUT_KEY;
use super::super::sample::Meta;
use super::Refusal;
use std::collections::BTreeMap;

/// The layout of the file with the largest over-read, for the refusal text and the stamp.
#[derive(Clone, Debug, PartialEq)]
pub struct Worst {
    pub path: String,
    pub shape: Vec<u64>,
    pub chunks: Option<Vec<u64>>,
    pub filtered: bool,
    pub ratio: f64,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct ReadPlan {
    pub items: usize,
    /// Items whose every read has a derived layout; the others count toward nothing below.
    pub items_with_layout: usize,
    pub decoded_bytes: u64,
    pub used_bytes: u64,
    /// The distinct filtered chunk rows the items use partly: what the cache must hold.
    pub working_set_bytes: u64,
    pub worst: Option<Worst>,
}

impl ReadPlan {
    /// Decoded over used bytes; 1.0 when nothing has a layout.
    pub fn ratio(&self) -> f64 {
        if self.used_bytes == 0 {
            1.0
        } else {
            self.decoded_bytes as f64 / self.used_bytes as f64
        }
    }
}

struct File<'a> {
    path: &'a str,
    elem: u64,
    filtered: bool,
    shape: Vec<u64>,
    chunks: Option<Vec<u64>>,
}

fn uints(m: &Meta) -> Option<Vec<u64>> {
    match m {
        Meta::List(v) => v
            .iter()
            .map(|x| match x {
                Meta::Int(i) => u64::try_from(*i).ok(),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn file(m: &Meta) -> Option<File<'_>> {
    let Meta::Tuple(f) = m else { return None };
    let [
        Meta::Str(path),
        Meta::Int(elem),
        Meta::Bool(filtered),
        shape,
        chunks,
    ] = f.as_slice()
    else {
        return None;
    };
    let shape = uints(shape)?;
    let chunks = match chunks {
        Meta::None => None,
        c => Some(uints(c).filter(|c| c.len() == shape.len() && !c.contains(&0))?),
    };
    Some(File {
        path,
        elem: u64::try_from(*elem).ok()?,
        filtered: *filtered,
        shape,
        chunks,
    })
}

/// One read of `f` at leading-axis `slice` (the whole array when `None`): decoded and used bytes,
/// and the cached chunk row `(row, bytes)` when it is a filtered chunk row used partly.
fn read(f: &File<'_>, slice: Option<i64>) -> (u64, u64, Option<(u64, u64)>) {
    let mut sel = f.shape.clone();
    let mut at = 0u64;
    if let (Some(s), Some(n0)) = (slice, f.shape.first()) {
        let s = if s < 0 { s + *n0 as i64 } else { s };
        at = s.max(0) as u64;
        sel[0] = 1;
    }
    let used = sel.iter().product::<u64>() * f.elem;
    let Some(c) = &f.chunks else {
        return (used, used, None);
    };
    let chunk = c.iter().product::<u64>() * f.elem;
    let grid: Vec<u64> = f.shape.iter().zip(c).map(|(n, c)| n.div_ceil(*c)).collect();
    if slice.is_none() || c.is_empty() {
        return (grid.iter().product::<u64>() * chunk, used, None);
    }
    let row = grid[1..].iter().product::<u64>() * chunk;
    let cached = (f.filtered && c[0] > 1).then_some((at / c[0], row));
    (row, used, cached)
}

/// The read plan of `index` from its entries' derived layouts.
pub fn read_plan(index: &Index) -> ReadPlan {
    let mut plan = ReadPlan {
        items: index.len(),
        ..ReadPlan::default()
    };
    let mut rows: BTreeMap<(&str, u64), u64> = BTreeMap::new();
    for e in &index.entries {
        let Some(files) = layouts(e) else { continue };
        plan.items_with_layout += 1;
        for f in files {
            let (decoded, used, cached) = read(&f, e.slice);
            plan.decoded_bytes += decoded;
            plan.used_bytes += used;
            if let Some((row, bytes)) = cached {
                rows.insert((f.path, row), bytes);
            }
            let ratio = decoded as f64 / used.max(1) as f64;
            if plan.worst.as_ref().is_none_or(|w| ratio > w.ratio) {
                plan.worst = Some(Worst {
                    path: f.path.to_owned(),
                    shape: f.shape.clone(),
                    chunks: f.chunks.clone(),
                    filtered: f.filtered,
                    ratio,
                });
            }
        }
    }
    plan.working_set_bytes = rows.values().sum();
    plan
}

/// Every read of `e` with its layout, `None` when any of them has none.
fn layouts(e: &Entry) -> Option<Vec<File<'_>>> {
    match e.derived(LAYOUT_KEY)? {
        Meta::List(v) if !v.is_empty() => v.iter().map(file).collect(),
        _ => None,
    }
}

const MIB: f64 = (1u64 << 20) as f64;

/// Refuses a shuffled pass over `plan` that decodes more than `max_ratio` times what it uses while
/// the per-process cache `budget` (bytes) cannot hold its working set.
pub fn check(plan: &ReadPlan, shuffled: bool, budget: u64, max_ratio: f64) -> Result<(), Refusal> {
    let option = Some("max_over_read_factor");
    if !(max_ratio.is_finite() && max_ratio >= 1.0) {
        let why = format!("{max_ratio} is not a ratio of at least 1.0");
        return Err(Refusal::new("loader", "read_plan", option, why));
    }
    let ratio = plan.ratio();
    if !shuffled || ratio <= max_ratio || plan.working_set_bytes <= budget {
        return Ok(());
    }
    let need = (plan.working_set_bytes as f64 / MIB).ceil();
    let layout = match &plan.worst {
        Some(w) => format!(
            "{} stores shape {:?} in chunks {:?}{}, so one slice decodes {:.1}x what it reads",
            w.path,
            w.shape,
            w.chunks.as_deref().unwrap_or(&[]),
            if w.filtered { " (compressed)" } else { "" },
            w.ratio
        ),
        None => "the files have no derived layout".to_owned(),
    };
    let why = format!(
        "a shuffled pass decodes {ratio:.1}x the bytes its items use (max_over_read_factor \
         {max_ratio}): {layout}. Its working set of {need} MiB exceeds the reader-cache budget of \
         {:.0} MiB per process, so each item re-decodes chunks evicted before reuse. Rechunk the \
         files one slice per chunk (scripts/data/rechunk_m4raw_kspace.py; items stay bitwise \
         equal) or set data.caching.strategy: ram with ram_budget_mb of at least {need}.",
        budget as f64 / MIB
    );
    Err(Refusal::new("loader", "shuffled_read", option, why))
}
