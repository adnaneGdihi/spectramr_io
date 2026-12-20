//! Manifest v1: a tree scanned, written, read back and split.

use super::super::core::error::Result;
use super::super::splits::naming::Naming;
use super::super::splits::strategy::{Post, SplitStrategy};
use super::clock::utc;
use super::load::load_index;
use super::model::{Manifest, parse};
use super::profile::{keys, profile_for};
use super::scan::build;
use super::source;
use super::write::manifest_text;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static N: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory removed on drop.
pub struct Tmp(pub PathBuf);

impl Tmp {
    pub fn new() -> Self {
        let base =
            std::env::var_os("CLAUDE_JOB_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let p = base.join(format!(
            "manifest_t_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }

    pub fn touch(&self, rel: &str, bytes: &[u8]) {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    /// The directories the profile `key` excludes, as the scan requires each to exist.
    pub fn with_excluded(&self, key: &str) -> &Self {
        self.with_excluded_at("", key)
    }

    pub fn with_excluded_at(&self, under: &str, key: &str) -> &Self {
        for d in &profile_for(key).unwrap().scan.exclude {
            self.touch(format!("{under}/{d}/.keep").trim_start_matches('/'), b"");
        }
        self
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub const WHEN: &str = "2026-12-17T00:00:00Z";

pub fn m4raw_tree() -> Tmp {
    let t = Tmp::new();
    t.with_excluded("m4raw_data_slicechunked");
    for (d, n) in [
        ("multicoil_train", "2022061001_T101"),
        ("multicoil_train", "2022061001_T102"),
        ("multicoil_train", "2022061002_T101"),
        ("multicoil_train", "2022061004_FLAIR01"),
        ("multicoil_val", "2022061003_FLAIR01"),
        ("multicoil_test", "2022061005_T201"),
    ] {
        t.touch(&format!("{d}/{n}.h5"), n.as_bytes());
    }
    t
}

pub fn try_built(t: &Tmp, key: &str, relocatable: bool) -> Result<Manifest> {
    t.with_excluded(key);
    build(&t.0, profile_for(key).unwrap(), WHEN, relocatable)
}

pub fn built(t: &Tmp, key: &str) -> Manifest {
    try_built(t, key, false).unwrap()
}

pub fn random(val: f64, test: f64) -> SplitStrategy<'static> {
    SplitStrategy::Random {
        val_fraction: val,
        test_fraction: test,
        group_by_identity: true,
    }
}

#[test]
fn m4raw_scan_fills_records_and_counts() {
    let t = m4raw_tree();
    let m = built(&t, "m4raw_data_slicechunked");
    assert_eq!(m.records.len(), 6);
    let r = &m.records[0];
    assert_eq!(
        (r.id.as_str(), r.subject_id.as_str(), r.contrast.as_str()),
        ("multicoil_test/2022061005_T201.h5", "2022061005", "T2")
    );
    assert_eq!(
        (
            r.repetition.as_deref(),
            r.split_hint.as_deref(),
            r.size_bytes
        ),
        (Some("01"), Some("test"), 15)
    );
    let counts = format!("{:?}", m.dataset);
    assert!(
        counts.contains("\"records\", Num(6.0, \"6\")")
            && counts.contains("\"subjects\", Num(5.0, \"5\")"),
        "{counts}"
    );
    assert_eq!(m.generated.str_at("created_utc"), Some(WHEN));
}

#[test]
fn round_trip_is_identical() {
    let t = m4raw_tree();
    let m = built(&t, "m4raw_data_slicechunked");
    let text = manifest_text(&m).unwrap();
    let back = parse(&text, "m.json").unwrap();
    assert_eq!(back, m);
    assert_eq!(
        manifest_text(&back).unwrap(),
        text,
        "read then write is byte-identical"
    );
    let file = t.0.join("m.json");
    let sha = source::write(&file, &m).unwrap();
    let r = source::read(&file).unwrap();
    assert_eq!((r.manifest, r.digest), (m, sha));
}

#[test]
fn every_profile_is_a_valid_block() {
    for key in keys() {
        let p = profile_for(key).unwrap();
        super::check::check_obj(&p.dataset().unwrap(), super::schema::DATASET, "dataset").unwrap();
        super::check::check_obj(&p.layout().unwrap(), super::schema::LAYOUT, "layout").unwrap();
    }
}

#[test]
fn bids_names_become_subject_session_run_contrast() {
    let t = Tmp::new();
    t.touch("sub-0001/sub-0001_ses-01_run-1_FLAIR_ulf.nii.gz", b"x");
    t.touch("sub-0001/sub-0001_ses-02_brainmask.nii.gz", b"x");
    t.touch("sub-0001/transforms/a.tfm", b"x");
    let m = built(&t, "ulf_paired_64mt_3t");
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| {
            (
                r.subject_id.as_str(),
                r.session.as_deref(),
                r.repetition.as_deref(),
                r.contrast.as_str(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("sub-0001", Some("ses-01"), Some("1"), "FLAIR_ulf"),
            ("sub-0001", Some("ses-02"), None, "brainmask")
        ]
    );
}

#[test]
fn fastmri_names_and_split_dirs() {
    let t = Tmp::new();
    t.touch("multicoil_train/file_brain_AXFLAIR_200_6002452.h5", b"x");
    t.touch("multicoil_val/file_brain_AXT2_201_6002999.h5", b"x");
    let m = built(&t, "brain_fastmri");
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| {
            (
                r.subject_id.as_str(),
                r.contrast.as_str(),
                r.split_hint.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("6002452", "AXFLAIR", Some("train")),
            ("6002999", "AXT2", Some("val"))
        ]
    );
}

#[test]
fn npy_slices_cfl_and_flat_nifti() {
    let t = Tmp::new();
    for i in 0..3 {
        t.touch(&format!("s1/img_{i}.npy"), b"x");
    }
    t.touch("s2/img_0.npy", b"x");
    let m = built(&t, "npy_slices");
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| (r.subject_id.as_str(), r.slice, r.n_slices))
        .collect();
    assert_eq!(
        got,
        [
            ("s1", Some(0), Some(3)),
            ("s1", Some(1), Some(3)),
            ("s1", Some(2), Some(3)),
            ("s2", Some(0), Some(1))
        ]
    );
    let c = Tmp::new();
    c.touch("a.cfl", b"x");
    c.touch("a.hdr", b"x");
    assert_eq!(built(&c, "bart_cfl").records.len(), 1);
    let n = Tmp::new();
    n.touch("p1.nii.gz", b"x");
    n.touch("p2.nii", b"x");
    assert_eq!(
        built(&n, "flat_nifti")
            .records
            .iter()
            .map(|r| r.subject_id.as_str())
            .collect::<Vec<_>>(),
        ["p1", "p2"]
    );
}

#[test]
fn relocatable_root_resolves_beside_the_manifest() {
    let t = m4raw_tree();
    let m = build(
        &t.0,
        profile_for("m4raw_data_slicechunked").unwrap(),
        WHEN,
        true,
    )
    .unwrap();
    assert_eq!(m.data_root, "");
    let file = t.0.join("m.json");
    source::write(&file, &m).unwrap();
    assert_eq!(source::read(&file).unwrap().root, t.0);
}

fn load(src: &Path, profile: Option<&str>, seed: u64) -> super::load::Indexed {
    load_index(
        src,
        profile,
        &random(0.2, 0.2),
        seed,
        &Post::default(),
        Naming::default(),
    )
    .unwrap()
}

#[test]
fn directory_and_manifest_split_alike_and_state_their_provenance() {
    let t = m4raw_tree();
    let m = built(&t, "m4raw_data_slicechunked");
    let file = t.0.join("m.json");
    let sha = source::write(&file, &m).unwrap();
    let (a, b) = (
        load(&t.0, Some("m4raw_data_slicechunked"), 7),
        load(&file, None, 7),
    );
    assert_eq!((&a.train, &a.val, &a.test), (&b.train, &b.val, &b.test));
    let total = a.train.len() + a.val.len() + a.test.len();
    assert_eq!(total, 6);
    assert_eq!(b.provenance.manifest_digest.as_deref(), Some(sha.as_str()));
    assert_eq!(a.provenance.manifest_digest, None);
    assert_eq!(a.manifest.records_digest(), m.records_digest());
    assert_eq!(
        (b.provenance.seed, b.manifest.kind()),
        (7, "m4raw_data_slicechunked")
    );
    assert_ne!(
        load(&file, None, 8).test,
        b.test,
        "the seed is the caller's"
    );
}

#[test]
fn leap_day() {
    assert_eq!(utc(1_709_164_800), "2024-02-29T00:00:00Z");
}

#[test]
fn the_split_columns_sit_at_their_key_slots() {
    use super::super::splits::identity::KEY_NAMES;
    use super::record::{FIELDS, SPLIT_COLUMNS};
    for (slot, field) in SPLIT_COLUMNS.iter().enumerate() {
        let Some(f) = field else { continue };
        assert!(FIELDS.contains(f), "{f} is no record column");
        let key = KEY_NAMES[slot];
        assert!(
            key == *f || (key, *f) == ("input_contrast", "contrast"),
            "{key} <- {f}"
        );
    }
}

#[test]
fn the_builder_names_are_the_vocabulary() {
    use super::model::Builder::{FromFiles, FromPairs, Scan};
    let got = [Scan, FromFiles, FromPairs].map(|b| b.name());
    assert_eq!(got, ["scan", "from_files", "from_pairs"]);
}
