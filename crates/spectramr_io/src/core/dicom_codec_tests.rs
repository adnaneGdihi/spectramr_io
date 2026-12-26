use super::*;

const fn spec(rows: usize, cols: usize, size: usize) -> FrameSpec {
    FrameSpec { rows, cols, size }
}

fn rle(segments: &[&[u8]]) -> Vec<u8> {
    let mut at = 64u32;
    let mut out = (segments.len() as u32).to_le_bytes().to_vec();
    for s in segments {
        out.extend(at.to_le_bytes());
        at += s.len() as u32;
    }
    out.resize(64, 0);
    segments.iter().for_each(|s| out.extend_from_slice(s));
    out
}

#[test]
fn rle_puts_the_most_significant_segment_last_in_each_sample() {
    // High bytes: a run of 4 ones. Low bytes: a no-op, two literals, a run of 2.
    let d = rle(&[&[253, 1], &[128, 1, 7, 8, 255, 9]]);
    let got = decode_frame(Codec::Rle, &d, spec(2, 2, 2)).unwrap();
    assert_eq!(got, [7, 1, 8, 1, 9, 1, 9, 1]);
    for n in 0..d.len() {
        assert!(
            decode_frame(Codec::Rle, &d[..n], spec(2, 2, 2)).is_err(),
            "{n}"
        );
    }
    assert!(decode_frame(Codec::Rle, &d, spec(2, 2, 1)).is_err());
    // A run longer than the image, and an offset outside the frame.
    assert!(decode_frame(Codec::Rle, &rle(&[&[129, 1]]), spec(2, 2, 1)).is_err());
    let mut far = d.clone();
    far[4..8].fill(0xFF);
    assert!(decode_frame(Codec::Rle, &far, spec(2, 2, 2)).is_err());
}

/// The worked example of ITU-T T.87 H.3.
const T87: [u8; 57] = [
    0xFF, 0xD8, 0xFF, 0xF7, 0, 11, 8, 0, 4, 0, 4, 1, 1, 0x11, 0, 0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 0,
    0, 0xC0, 0x00, 0x00, 0x6C, 0x80, 0x20, 0x8E, 0x01, 0xC0, 0x00, 0x00, 0x57, 0x40, 0x00, 0x00,
    0x6E, 0xE6, 0x00, 0x00, 0x01, 0xBC, 0x18, 0x00, 0x00, 0x05, 0xD8, 0x00, 0x00, 0x91, 0x60, 0xFF,
    0xD9,
];

#[test]
fn jpegls_decodes_the_example_of_the_recommendation() {
    let want = [
        0, 0, 90, 74, 68, 50, 43, 205, 64, 145, 145, 145, 100, 145, 145, 145,
    ];
    assert_eq!(
        decode_frame(Codec::JpegLs, &T87, spec(4, 4, 1)).unwrap(),
        want
    );
    // Short of the last code (bytes 53, 54), every truncation is an error.
    for n in 0..53 {
        assert!(
            decode_frame(Codec::JpegLs, &T87[..n], spec(4, 4, 1)).is_err(),
            "{n}"
        );
    }
    assert!(decode_frame(Codec::JpegLs, &T87, spec(4, 5, 1)).is_err());
    let mut near = T87;
    near[22] = 1;
    let e = decode_frame(Codec::JpegLs, &near, spec(4, 4, 1)).unwrap_err();
    assert!(e.to_string().contains("NEAR 1"), "{e}");
}

#[test]
fn corrupt_streams_end_in_a_result_never_a_panic() {
    // Every single-byte change of the example, under each decoder.
    for i in 0..T87.len() {
        for v in [0, 1, 0x7F, 0x80, 0xFF] {
            let mut d = T87;
            d[i] = v;
            for c in [
                Codec::Rle,
                Codec::JpegLossless,
                Codec::JpegLs,
                Codec::Jpeg2000,
            ] {
                let _ = decode_frame(c, &d, spec(4, 4, 1));
            }
        }
    }
}

#[test]
fn fragments_map_to_frames_or_raise() {
    let soi = |v: u8| vec![0xFF, 0xD8, v, v];
    let tail = |v: u8| vec![v; 6];
    let parts = vec![soi(1), tail(2), soi(3), tail(4)];
    let starts = |table: &[u32], parts: &[Vec<u8>], frames| {
        Fragments::new(Codec::JpegLs, table, parts.to_vec(), frames).map(|f| f.starts)
    };
    assert_eq!(starts(&[], &parts, 4).unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!(starts(&[], &parts, 1).unwrap(), [0, 4]);
    // Items of 4 and 6 bytes, each behind an 8-byte header: the second frame begins at 26.
    assert_eq!(starts(&[0, 26], &parts, 2).unwrap(), [0, 2, 4]);
    assert_eq!(starts(&[], &parts, 2).unwrap(), [0, 2, 4]);
    assert!(starts(&[0, 25], &parts, 2).is_err());
    assert!(starts(&[], &parts, 3).is_err());
    assert!(starts(&[], &[], 1).is_err());
}
