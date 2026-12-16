//! GIPL header rules: dimension from the four sizes, type codes, magic and the refusals.

use super::error::Error;
use super::gipl::{HEADER, parse};

fn head(dims: [u16; 4], code: u16, pix: [f32; 4]) -> [u8; HEADER] {
    let mut b = [0u8; HEADER];
    for (i, d) in dims.iter().enumerate() {
        b[2 * i..2 * i + 2].copy_from_slice(&d.to_be_bytes());
    }
    b[8..10].copy_from_slice(&code.to_be_bytes());
    for (i, p) in pix.iter().enumerate() {
        b[10 + 4 * i..14 + 4 * i].copy_from_slice(&p.to_be_bytes());
    }
    b[252..].copy_from_slice(&4_026_526_128u32.to_be_bytes());
    b
}

#[test]
fn dimension_follows_the_sizes() {
    let one = [1.0; 4];
    assert_eq!(
        parse(&head([4, 3, 0, 0], 15, one), "f").unwrap().dims,
        [4, 3]
    );
    assert_eq!(
        parse(&head([4, 3, 1, 1], 15, one), "f").unwrap().dims,
        [4, 3, 1]
    );
    assert_eq!(
        parse(&head([4, 3, 2, 0], 15, one), "f").unwrap().dims,
        [4, 3, 2]
    );
    assert_eq!(
        parse(&head([4, 3, 2, 2], 15, one), "f").unwrap().dims,
        [4, 3, 2, 2]
    );
}

#[test]
fn negative_pixdim_is_kept_for_the_affine() {
    let h = parse(&head([4, 3, 2, 1], 16, [-1.0, 2.0, -3.0, 1.0]), "f").unwrap();
    assert_eq!(h.pixdim, [-1.0, 2.0, -3.0]);
}

#[test]
fn refusals_name_the_file() {
    let one = [1.0; 4];
    let mut bad = head([4, 3, 2, 1], 15, one);
    bad[255] ^= 1;
    for (b, want_unsupported) in [
        (bad, false),
        (head([4, 3, 2, 1], 32, one), true),
        (head([4, 3, 2, 1], 3, one), false),
        (head([0, 3, 2, 1], 15, one), false),
        (head([4, 3, 0, 2], 15, one), false),
        (head([4, 3, 2, 1], 15, [0.0, 1.0, 1.0, 1.0]), false),
        (head([4, 3, 2, 1], 15, [f32::NAN, 1.0, 1.0, 1.0]), false),
    ] {
        let e = parse(&b, "some.gipl").unwrap_err();
        assert!(e.to_string().contains("some.gipl"), "{e}");
        assert_eq!(matches!(e, Error::Unsupported(_)), want_unsupported, "{e}");
    }
}
