use super::*;

fn decode(bytes: &[u8]) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info, buf)
}

fn noisy_u16(n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| (i.wrapping_mul(2654435761) >> 5) as u16)
        .collect()
}

#[test]
fn eight_bit_grey_and_rgba_round_trip() {
    for c in [1usize, 3, 4] {
        let px: Vec<u8> = (0..7 * 5 * c).map(|i| (i * 37 % 251) as u8).collect();
        let shape = if c == 1 { vec![7, 5] } else { vec![7, 5, c] };
        let bytes = encode(Pixels::U8(&px), &shape, Compression::Fast, Filter::Adaptive).unwrap();
        let (info, got) = decode(&bytes);
        assert_eq!(
            (info.height, info.width, info.bit_depth),
            (7, 5, BitDepth::Eight)
        );
        assert_eq!(got, px);
    }
}

#[test]
fn sixteen_bit_colour_is_written_big_endian() {
    let px = noisy_u16(6 * 4 * 3);
    let bytes = encode(
        Pixels::U16(&px),
        &[6, 4, 3],
        Compression::Balanced,
        Filter::Sub,
    )
    .unwrap();
    let (info, got) = decode(&bytes);
    assert_eq!(
        (info.color_type, info.bit_depth),
        (ColorType::Rgb, BitDepth::Sixteen)
    );
    let want: Vec<u8> = px.iter().flat_map(|v| v.to_be_bytes()).collect();
    assert_eq!(got, want);
}

#[test]
fn the_filter_argument_survives_set_compression() {
    let px: Vec<u8> = (0..64 * 64).map(|i| (i * 7 % 256) as u8).collect();
    let encode_with = |f| encode(Pixels::U8(&px), &[64, 64], Compression::Fast, f).unwrap();
    let none = encode_with(Filter::NoFilter);
    let sub = encode_with(Filter::Sub);
    assert_ne!(none, sub);
    assert_eq!(decode(&none).1, decode(&sub).1);
}

#[test]
fn bad_layouts_and_names_are_rejected() {
    assert!(layout(&[4]).is_err());
    assert!(layout(&[4, 4, 2]).is_err());
    assert!(layout(&[0, 4]).is_err());
    assert!(layout(&[2, 2, 2, 1]).is_err());
    assert!(compression("balanced").is_err());
    assert!(filter("average").is_err());
    assert!(encode(Pixels::U8(&[0; 3]), &[2, 2], Compression::Fast, Filter::Sub).is_err());
}
