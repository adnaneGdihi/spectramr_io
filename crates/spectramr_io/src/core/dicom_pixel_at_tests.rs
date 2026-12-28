use super::super::dicom::{NATIVE_SYNTAXES, read_header};
use super::super::dicom_plan::tests::{scratch, write};
use super::super::dicom_source::Source;
use super::*;
use dicom_core::{DataElement, VR};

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
        Samples::Coded(_) => unreachable!("a native file"),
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

#[test]
fn eight_bit_samples_in_big_endian_words_come_back_in_order() {
    // Four frames of 1 x 3: odd frames start inside a word.
    let d = scratch("pixel_ow8");
    let f = write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[2]);
    let mut obj = dicom_object::open_file(&f).unwrap();
    for (tag, v) in [
        (tags::ROWS, 1u16),
        (tags::BITS_ALLOCATED, 8),
        (tags::BITS_STORED, 8),
        (tags::HIGH_BIT, 7),
    ] {
        obj.put(DataElement::new(tag, VR::US, PrimitiveValue::from(v)));
    }
    let n = PrimitiveValue::from("4");
    obj.put(DataElement::new(tags::NUMBER_OF_FRAMES, VR::IS, n));
    let want: Vec<u8> = (1..=12).collect();
    let words = want.chunks(2).map(|p| u16::from_le_bytes([p[0], p[1]]));
    let words = PrimitiveValue::U16(words.collect());
    obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, words));
    obj.write_to_file(&f).unwrap();

    let h = read_header(&Source::file(&f), false).unwrap();
    let at = h.pixel_at.expect("PixelData ends the file");
    let parsed = Header {
        pixel_at: None,
        ..h.clone()
    };
    for h in [&h, &parsed] {
        let s = pixel_samples(h).unwrap();
        assert_eq!(bytes(s, h), want);
    }
    let src = h.src.open().unwrap();
    for k in 0..4 {
        let got = with_frame(&src, &h, at, k, |f| match f {
            Frame::Bytes(b) => b.to_vec(),
            Frame::Words(_) => unreachable!("read at the offset"),
        });
        assert_eq!(got.unwrap(), want[3 * k..3 * k + 3], "frame {k}");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
