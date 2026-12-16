use super::super::dicom::{Error, NATIVE_SYNTAXES};
use super::super::dicom_plan::tests::{scratch, write};
use super::super::dicom_plan::{Plan, fill};
use super::super::select::Selector;
use super::*;

fn read(data: &[u8], force: bool) -> Result<Vec<u16>, Error> {
    let sel = Selector::all();
    let p = Plan::open_bytes(data.into(), &sel, None, force)?;
    let mut out = vec![0u16; 6];
    fill(&p, &mut out)?;
    assert_eq!(p.out_shape, vec![2, 3]);
    Ok(out)
}

/// The data set after the preamble, `DICM` and the file meta group.
fn dataset_of(file: &[u8]) -> &[u8] {
    let glen = u32::from_le_bytes(file[140..144].try_into().unwrap()) as usize;
    &file[144 + glen..]
}

fn file(tag: &str, ts: &str) -> Vec<u8> {
    let d = scratch(tag);
    let bytes = std::fs::read(write(&d, "a.dcm", Some(2), ts)).unwrap();
    std::fs::remove_dir_all(&d).unwrap();
    bytes
}

const WANT: [u16; 6] = [200, 201, 202, 203, 204, 205];

#[test]
fn a_part10_buffer_reads_as_the_file_does_in_every_native_syntax() {
    for (k, ts) in NATIVE_SYNTAXES.iter().enumerate() {
        let f = file(&format!("part10_{k}"), ts);
        assert_eq!(read(&f, false).unwrap(), WANT, "{ts}");
        assert_eq!(read(&f, true).unwrap(), WANT, "{ts} forced");
    }
}

#[test]
fn a_stream_without_the_preamble_needs_force() {
    let f = file("nopreamble", NATIVE_SYNTAXES[1]);
    for cut in [128, 132] {
        let err = read(&f[cut..], false).unwrap_err();
        assert!(
            matches!(&err, Error::Value(m) if m.contains("no DICM magic")),
            "{err}"
        );
        assert_eq!(read(&f[cut..], true).unwrap(), WANT, "cut {cut}");
    }
}

#[test]
fn a_bare_data_set_reads_as_implicit_or_explicit_little_endian() {
    for ts in &NATIVE_SYNTAXES[..2] {
        let f = file("bare", ts);
        let bare = dataset_of(&f);
        assert!(read(bare, false).is_err());
        assert_eq!(read(bare, true).unwrap(), WANT, "{ts}");
    }
}

#[test]
fn big_endian_framing_and_garbage_raise() {
    let f = file("bigendian", NATIVE_SYNTAXES[2]);
    assert!(read(dataset_of(&f), true).is_err());
    let junk: Vec<u8> = (0..400u32).map(|i| (i * 7 + 3) as u8).collect();
    assert!(read(&junk, true).is_err());
    assert!(read(&junk[..5], true).is_err());
}

#[test]
fn a_directory_is_not_a_forced_file() {
    let d = scratch("forcedir");
    assert!(matches!(read_file(&d), Err(Error::Value(m)) if m.contains("series directory")));
    std::fs::remove_dir_all(&d).unwrap();
}
