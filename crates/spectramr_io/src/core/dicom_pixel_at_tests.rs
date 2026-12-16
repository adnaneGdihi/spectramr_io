use super::super::dicom::{NATIVE_SYNTAXES, read_header};
use super::super::dicom_plan::tests::{scratch, write};
use super::super::dicom_source::Source;
use super::*;

fn bytes(s: Samples, h: &Header) -> Vec<u8> {
    match s {
        Samples::Bytes(b) => b,
        Samples::Words(w) => w
            .iter()
            .flat_map(|v| {
                if h.big_endian() {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                }
            })
            .collect(),
    }
}

#[test]
fn offset_read_gives_the_parser_bytes_in_every_native_syntax() {
    let d = scratch("pixel_at");
    for (k, ts) in NATIVE_SYNTAXES.iter().enumerate() {
        let f = write(&d, &format!("{k}.dcm"), Some(k as i32 + 1), ts);
        let h = read_header(&Source::file(&f), false).unwrap();
        let at = h.pixel_at.expect("PixelData ends these files");
        assert_eq!(at + 12, std::fs::metadata(&f).unwrap().len());
        let fast = bytes(pixel_samples(&h).unwrap(), &h);
        let parsed = Header {
            pixel_at: None,
            ..h.clone()
        };
        assert_eq!(
            fast,
            bytes(pixel_samples(&parsed).unwrap(), &parsed),
            "{ts}"
        );
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn trailing_bytes_after_pixel_data_fall_back_to_the_parser() {
    let d = scratch("pixel_tail");
    let f = write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let mut raw = std::fs::read(&f).unwrap();
    // Data Set Trailing Padding (FFFC,FFFC) OB of length 0 after PixelData.
    raw.extend_from_slice(&[0xFC, 0xFF, 0xFC, 0xFF, b'O', b'B', 0, 0, 0, 0, 0, 0]);
    std::fs::write(&f, &raw).unwrap();
    let h = read_header(&Source::file(&f), false).unwrap();
    assert_eq!(h.pixel_at, None);
    let src = Source::file(&f);
    let file = src.open().unwrap();
    let mut wrong = h.clone();
    wrong.rows += 1; // a length the element does not have
    assert_eq!(pixel_at(&file, raw.len() as u64 - 12, &wrong), None);
    std::fs::remove_dir_all(&d).unwrap();
}
