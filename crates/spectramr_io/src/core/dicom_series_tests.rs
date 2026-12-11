use super::super::dicom::NATIVE_SYNTAXES;
use super::super::dicom_plan::tests::{scratch, write};
use super::super::read_cache::RACY_NS;
use super::*;

/// Past the racy window of everything written so far, so the memo may keep the listing.
fn age_past_racy_window() {
    std::thread::sleep(std::time::Duration::from_nanos(
        RACY_NS as u64 + 100_000_000,
    ));
}

#[test]
fn a_second_read_reuses_the_headers_until_the_directory_changes() {
    let d = scratch("series_memo");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    write(&d, "b.dcm", Some(2), NATIVE_SYNTAXES[1]);
    age_past_racy_window();
    let first = series_headers(&d).unwrap();
    let again = series_headers(&d).unwrap();
    assert!(
        Arc::ptr_eq(&first, &again),
        "unchanged listing must hit the memo"
    );
    write(&d, "c.dcm", Some(3), NATIVE_SYNTAXES[1]);
    assert_eq!(series_headers(&d).unwrap().len(), 3);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_same_size_rewrite_in_the_same_tick_is_read_again() {
    let d = scratch("series_racy");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let b = write(&d, "b.dcm", Some(2), NATIVE_SYNTAXES[1]);
    let before = std::fs::metadata(&b).unwrap();
    let first = series_headers(&d).unwrap();
    // Same size (InstanceNumber "2" -> "8"), old mtime restored: only the racy rule can tell.
    write(&d, "b.dcm", Some(8), NATIVE_SYNTAXES[1]);
    let f = std::fs::File::options().write(true).open(&b).unwrap();
    f.set_modified(before.modified().unwrap()).unwrap();
    assert_eq!(std::fs::metadata(&b).unwrap().len(), before.len());
    let second = series_headers(&d).unwrap();
    assert!(
        !Arc::ptr_eq(&first, &second),
        "fresh files must not be memoised"
    );
    assert_eq!(
        second.iter().map(|h| h.instance).collect::<Vec<_>>(),
        [Some(1), Some(8)]
    );
    std::fs::remove_dir_all(&d).unwrap();
}
