use super::super::dicom::NATIVE_SYNTAXES;
use super::super::dicom_plan::tests::{scratch, write};
use super::*;

#[test]
fn a_second_read_reuses_the_headers_until_the_directory_changes() {
    let d = scratch("series_memo");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    write(&d, "b.dcm", Some(2), NATIVE_SYNTAXES[1]);
    let first = series_headers(&d).unwrap();
    let again = series_headers(&d).unwrap();
    assert!(
        Arc::ptr_eq(&first, &again),
        "unchanged listing must hit the memo"
    );
    write(&d, "c.dcm", Some(3), NATIVE_SYNTAXES[1]);
    let grown = series_headers(&d).unwrap();
    assert_eq!(grown.len(), 3);
    std::fs::remove_file(d.join("c.dcm")).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    // Rewritten in place with other content: a new ctime/mtime, so a new stamp.
    write(&d, "b.dcm", Some(7), NATIVE_SYNTAXES[1]);
    let rewritten = series_headers(&d).unwrap();
    assert_eq!(
        rewritten.iter().map(|h| h.instance).collect::<Vec<_>>(),
        [Some(1), Some(7)]
    );
    std::fs::remove_dir_all(&d).unwrap();
}
