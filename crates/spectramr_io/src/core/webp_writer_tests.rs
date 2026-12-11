use super::*;

fn decode(bytes: &[u8]) -> (u32, u32, bool, Vec<u8>) {
    let mut d = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).unwrap();
    let (w, h) = d.dimensions();
    let alpha = d.has_alpha();
    let mut buf = vec![0u8; d.output_buffer_size().unwrap()];
    d.read_image(&mut buf).unwrap();
    (w, h, alpha, buf)
}

fn noisy(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
        .collect()
}

#[test]
fn lossless_round_trips_every_layout_exactly() {
    for c in [1usize, 3, 4] {
        let px = noisy(19 * 13 * c);
        let bytes = encode(&px, (19, 13, c), Mode::Lossless).unwrap();
        let (w, h, alpha, got) = decode(&bytes);
        assert_eq!((w, h, alpha), (19, 13, c == 4));
        // The decoder returns grey as RGB.
        let want: Vec<u8> = if c == 1 {
            px.iter().flat_map(|&v| [v, v, v]).collect()
        } else {
            px
        };
        assert_eq!(got, want, "c={c}");
    }
}

#[test]
fn lossy_gives_a_decodable_file_of_the_right_size() {
    for c in [1usize, 3, 4] {
        let px: Vec<u8> = (0..32 * 24 * c).map(|i| ((i / c) % 256) as u8).collect();
        let bytes = encode(
            &px,
            (32, 24, c),
            Mode::Lossy {
                quality: 88.0,
                method: 4,
            },
        )
        .unwrap();
        assert_eq!(&bytes[8..12], b"WEBP");
        let (w, h, alpha, _) = decode(&bytes);
        assert_eq!((w, h, alpha), (32, 24, c == 4));
    }
}

#[test]
fn mode_refuses_what_it_does_not_apply() {
    assert_eq!(
        mode(false, None, None),
        Ok(Mode::Lossy {
            quality: 80.0,
            method: 4
        })
    );
    assert_eq!(mode(true, None, None), Ok(Mode::Lossless));
    for bad in [
        mode(true, Some(90.0), None),
        mode(true, None, Some(4)),
        mode(false, Some(101.0), None),
        mode(false, Some(-1.0), None),
        mode(false, None, Some(7)),
        mode(false, None, Some(-1)),
    ] {
        assert!(bad.is_err(), "{bad:?}");
    }
}

#[test]
fn bad_shapes_and_sizes_raise() {
    assert!(layout(&[4]).is_err() && layout(&[4, 4, 2]).is_err() && layout(&[4, 4, 3, 1]).is_err());
    assert!(encode(&[0; 5], (2, 2, 1), Mode::Lossless).is_err());
    assert!(encode(&[], (0, 2, 1), Mode::Lossless).is_err());
}
