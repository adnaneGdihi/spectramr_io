//! Planted shapes for `read_plan::check`: the measured M4Raw case (36 files, 18 slices, column
//! chunks `(18, 4, 256, 1)` under gzip) shuffled under the 512 MiB default is refused; the same
//! with a budget above the working set, with one chunk per slice, or in sequential order passes.

use super::super::datasets::index::{Entry, Index};
use super::super::datasets::read_layout::LAYOUT_KEY;
use super::super::sample::Meta;
use super::read_plan::{check, read_plan};

const SHAPE: [u64; 4] = [18, 4, 256, 256];
const COLUMN: [u64; 4] = [18, 4, 256, 1];
const SLICE: [u64; 4] = [1, 4, 256, 256];
const MIB: u64 = 1 << 20;
const MAX: f64 = 2.0;

fn ints(v: &[u64]) -> Meta {
    Meta::List(v.iter().map(|&x| Meta::Int(x as i64)).collect())
}

fn layout(path: &str, chunks: Option<&[u64]>, filtered: bool) -> Meta {
    Meta::Tuple(vec![
        Meta::Str(path.into()),
        Meta::Int(8),
        Meta::Bool(filtered),
        ints(&SHAPE),
        chunks.map_or(Meta::None, ints),
    ])
}

/// `files` files of 18 slices, one entry per slice reading its own file.
fn index(files: usize, chunks: Option<&[u64]>, filtered: bool) -> Index {
    let mut entries = Vec::new();
    for f in 0..files {
        let path = format!("/d/{f}_T1{:02}.h5", f % 3 + 1);
        for s in 0..SHAPE[0] as i64 {
            let mut e = Entry::new(path.clone(), Some(s));
            e.links = vec![("rep".into(), path.clone())];
            e.derived = vec![(
                LAYOUT_KEY.into(),
                Meta::List(vec![layout(&path, chunks, filtered)]),
            )];
            entries.push(e);
        }
    }
    Index {
        family: "m4raw_repetition".into(),
        options: Vec::new(),
        entries,
    }
}

#[test]
fn column_chunks_over_read_by_the_slice_count_and_hold_one_row_per_file() {
    let p = read_plan(&index(36, Some(&COLUMN), true));
    assert_eq!((p.items, p.items_with_layout), (648, 648));
    assert!((p.ratio() - 18.0).abs() < 1e-12, "{}", p.ratio());
    assert_eq!(p.working_set_bytes, 36 * 18 * 4 * 256 * 256 * 8);
    assert_eq!(
        p.worst.as_ref().unwrap().chunks.as_deref(),
        Some(&COLUMN[..])
    );
}

#[test]
fn a_shuffled_column_chunked_pass_under_the_default_budget_is_refused_by_name() {
    let p = read_plan(&index(36, Some(&COLUMN), true));
    let r = check(&p, true, 512 * MIB, MAX).unwrap_err();
    assert_eq!(
        (r.area.as_str(), r.kind.as_str(), r.option.as_deref()),
        ("loader", "shuffled_read", Some("max_over_read_factor"))
    );
    for want in [
        "18.0x",
        "chunks [18, 4, 256, 1]",
        "shape [18, 4, 256, 256]",
        "1296 MiB",
        "512 MiB",
        "Rechunk the files one slice per chunk",
        "ram_budget_mb of at least 1296",
    ] {
        assert!(r.reason.contains(want), "{want:?} not in {}", r.reason);
    }
    // Cache off: a zero budget is below any working set.
    assert!(check(&p, true, 0, MAX).is_err());
}

#[test]
fn a_budget_above_the_working_set_is_accepted() {
    let p = read_plan(&index(36, Some(&COLUMN), true));
    assert!(check(&p, true, 2048 * MIB, MAX).is_ok());
    assert!(check(&p, true, p.working_set_bytes, MAX).is_ok());
    assert!(check(&p, true, p.working_set_bytes - 1, MAX).is_err());
}

#[test]
fn one_chunk_per_slice_is_accepted_and_needs_no_cache() {
    let p = read_plan(&index(36, Some(&SLICE), true));
    assert!((p.ratio() - 1.0).abs() < 1e-12);
    assert_eq!(p.working_set_bytes, 0);
    assert!(check(&p, true, 0, MAX).is_ok());
}

#[test]
fn a_sequential_pass_is_accepted() {
    let p = read_plan(&index(36, Some(&COLUMN), true));
    assert!(check(&p, false, 0, MAX).is_ok());
}

#[test]
fn unfiltered_or_contiguous_data_holds_nothing_in_the_cache() {
    let p = read_plan(&index(36, Some(&COLUMN), false));
    assert_eq!(p.working_set_bytes, 0);
    assert!(check(&p, true, 0, MAX).is_ok());
    let c = read_plan(&index(4, None, false));
    assert!((c.ratio() - 1.0).abs() < 1e-12);
}

#[test]
fn the_threshold_decides_and_must_be_a_ratio() {
    let p = read_plan(&index(36, Some(&COLUMN), true));
    assert!(check(&p, true, 0, 18.0).is_ok());
    assert!(check(&p, true, 0, 17.9).is_err());
    for bad in [0.5, f64::NAN, f64::INFINITY] {
        let r = check(&p, false, 0, bad).unwrap_err();
        assert_eq!(r.kind, "read_plan");
    }
}

#[test]
fn an_entry_without_a_layout_counts_toward_nothing() {
    let mut ix = index(2, Some(&COLUMN), true);
    ix.entries[0].derived.clear();
    ix.entries[1].derived = vec![(LAYOUT_KEY.into(), Meta::List(vec![Meta::None]))];
    let p = read_plan(&ix);
    assert_eq!((p.items, p.items_with_layout), (36, 34));
    assert!((p.ratio() - 18.0).abs() < 1e-12);
}

#[test]
fn a_whole_volume_read_decodes_every_chunk_once() {
    let mut ix = index(1, Some(&COLUMN), true);
    ix.entries.truncate(1);
    ix.entries[0].slice = None;
    let p = read_plan(&ix);
    assert!((p.ratio() - 1.0).abs() < 1e-12);
    assert_eq!(p.working_set_bytes, 0);
}
