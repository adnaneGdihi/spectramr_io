//! The volume and slice read of a dataset: the kept headers are used while the files are the ones
//! they describe, and never after.

use super::super::dicom::NATIVE_SYNTAXES;
use super::super::dicom_plan::tests::{scratch, write};
use super::super::read_cache::RACY_NS;
use super::super::reader::Reader;
use super::*;

fn series(tag: &str) -> std::path::PathBuf {
    let d = scratch(tag);
    for (name, i) in [("a.dcm", 1), ("b.dcm", 2), ("c.dcm", 3)] {
        write(&d, name, Some(i), NATIVE_SYNTAXES[1]);
    }
    std::thread::sleep(std::time::Duration::from_nanos(
        RACY_NS as u64 + 100_000_000,
    ));
    d
}

/// The first sample of slice `k`: 100 times its InstanceNumber.
fn first(d: &Path, k: i64) -> u16 {
    let p = open(d, None, Some(k)).unwrap();
    assert_eq!(p.out_shape, [2, 3]);
    let mut out = vec![0u8; 12];
    p.read_into(&mut out).unwrap();
    u16::from_le_bytes([out[0], out[1]])
}

fn kept(d: &Path) -> bool {
    let key = MemoKey::DicomVolume(d.to_owned(), None, FileId::stat(d).unwrap());
    read_cache::memo_get::<Volume>(&key).is_some()
}

#[test]
fn a_slice_is_the_slice_of_the_volume_and_keeps_the_headers() {
    let d = series("one_slice");
    let whole = open(&d, None, None).unwrap();
    assert_eq!(whole.out_shape, [3, 2, 3]);
    assert!(kept(&d));
    assert_eq!([first(&d, 0), first(&d, 2), first(&d, -1)], [100, 300, 300]);
    assert!(open(&d, None, Some(3)).is_err());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_rewritten_slice_file_is_read_again_under_its_new_header() {
    let d = series("one_rewrite");
    assert_eq!(first(&d, 1), 200);
    assert!(kept(&d));
    // In place, so the folder's own identity stays: only the file's tells.
    write(&d, "b.dcm", Some(9), NATIVE_SYNTAXES[1]);
    assert_eq!([first(&d, 1), first(&d, 2)], [300, 900]);
    std::fs::remove_dir_all(&d).unwrap();
}

/// The InstanceNumbers of the whole volume, in slice order.
fn instances(d: &Path) -> Vec<Option<i64>> {
    let p = open(d, None, None).unwrap();
    p.picked.iter().map(|s| p.files[s.file].instance).collect()
}

#[test]
fn a_whole_volume_checks_every_file_of_its_own() {
    let d = series("one_whole");
    assert_eq!(instances(&d), [Some(1), Some(2), Some(3)]);
    assert!(kept(&d));
    write(&d, "b.dcm", Some(9), NATIVE_SYNTAXES[1]);
    assert_eq!(instances(&d), [Some(1), Some(3), Some(9)]);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_new_file_in_the_folder_gives_a_new_volume() {
    let d = series("one_added");
    assert_eq!(first(&d, -1), 300);
    write(&d, "d.dcm", Some(4), NATIVE_SYNTAXES[1]);
    assert_eq!(first(&d, -1), 400);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn an_unknown_volume_raises_with_the_names() {
    let d = scratch("one_unknown");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let Err(e) = open(&d, Some("echo7"), None) else {
        panic!("no such volume")
    };
    let e = e.to_string();
    assert!(e.contains("echo7") && e.contains("it holds"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}
