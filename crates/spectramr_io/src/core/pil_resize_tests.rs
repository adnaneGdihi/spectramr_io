use super::*;

#[test]
fn thumbnail_size_keeps_the_aspect_and_never_upscales() {
    assert_eq!(thumbnail_size(4000, 3000, 1200, 4800), Some((1200, 900)));
    assert_eq!(thumbnail_size(1000, 800, 1200, 4800), None);
    assert_eq!(thumbnail_size(100, 1000, 50, 50), Some((5, 50)));
    assert_eq!(thumbnail_size(1000, 1, 10, 10), Some((10, 1)));
}

#[test]
fn a_flat_image_stays_flat_through_every_path() {
    for (w, h, c) in [(40, 30, 1), (400, 90, 3), (37, 41, 4)] {
        let src = vec![200u8; w * h * c];
        let (out, tw, th) = thumbnail(&src, (w, h, c), (12, 12));
        assert_eq!(out.len(), tw * th * c);
        assert!(out.iter().all(|&v| v == 200), "{w}x{h}x{c}");
    }
}

#[test]
fn an_image_that_fits_is_returned_unchanged() {
    let src: Vec<u8> = (0..5 * 4 * 3).map(|i| i as u8).collect();
    assert_eq!(thumbnail(&src, (5, 4, 3), (8, 8)), (src, 5, 4));
}

#[test]
fn the_taps_sum_to_one_in_fixed_point() {
    for (inp, out) in [(100, 30), (31, 30), (4000, 1200), (7, 3)] {
        for (_, k) in coeffs(inp, 0.0, inp as f64, out) {
            let s: i64 = k.iter().map(|&v| i64::from(v)).sum();
            assert!(
                (s - (1 << PRECISION_BITS)).abs() <= k.len() as i64,
                "{inp}->{out}"
            );
        }
    }
}

#[test]
fn reduce_rounds_the_block_mean_and_handles_partial_blocks() {
    let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
    let (out, w, h) = reduce(&src, (3, 3, 1), (2, 2));
    assert_eq!((w, h), (2, 2));
    assert_eq!(
        out,
        vec![
            (1 + 2 + 4 + 5 + 2) / 4,
            (3_u8 + 6).div_ceil(2),
            (7_u8 + 8).div_ceil(2),
            9
        ]
    );
}

#[test]
fn reduce_truncates_the_reciprocal_as_pillow_does() {
    // A 3x3 block summing to 1031: exact rounding gives 115, Pillow's fixed point gives 114.
    let mut src = [114u8; 9];
    src[0] = 114 + (1031 - 1026) as u8;
    assert_eq!(reduce(&src, (3, 3, 1), (3, 3)).0, vec![114]);
}
