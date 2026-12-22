//! The scanning stack: the plain stack's bytes, plus whether any item holds an inf or NaN.

use super::super::core::dtype::DType;
use super::super::core::dtype::as_bytes;
use super::checked::stack_scanned;
use super::tests::ramp;

#[test]
fn the_scanning_stack_copies_as_the_stack_and_sees_a_special_value_anywhere() {
    let n = (64 << 10) / 4 + 37; // one piece and a tail per item
    let clean = [ramp(n, 0.5), ramp(n, -2.0)];
    for at in [
        None,
        Some(0),
        Some(n - 1),
        Some(n),
        Some(n + (64 << 10) / 4),
        Some(2 * n - 1),
    ] {
        let mut items = clean.clone();
        if let Some(i) = at {
            items[i / n][i % n] = f32::INFINITY;
        }
        let views: Vec<&[u8]> = items.iter().map(|v| as_bytes(v)).collect();
        for t in [1, 3] {
            let mut out = vec![0u8; 8 * n];
            let seen = stack_scanned(DType::F32, &views, &mut out, t).unwrap();
            assert_eq!(seen, Some(at.is_some()), "at {at:?}, t={t}");
            assert_eq!(out, views.concat());
        }
    }
    // An item large enough for streamed stores, into a destination off the 16-byte grid.
    let big = ramp((4 << 20) / 4 + 3, 1.0);
    let views = [as_bytes(&big), as_bytes(&big)];
    let mut out = vec![0u8; 8 * big.len() + 1];
    let seen = stack_scanned(DType::F32, &views, &mut out[1..], 2).unwrap();
    assert!(seen == Some(false) && out[1..] == views.concat());
    // A subnormal, a huge finite value and -0.0 are finite; float64 and half words are scanned.
    let v = [f64::MIN_POSITIVE / 2.0, f64::MAX, -0.0, f64::NAN];
    let mut out = vec![0u8; 24];
    let (ok, bad) = (as_bytes(&v[..3]), as_bytes(&v[1..]));
    assert_eq!(
        stack_scanned(DType::F64, &[ok], &mut out, 1).unwrap(),
        Some(false)
    );
    assert_eq!(
        stack_scanned(DType::C128, &[bad], &mut out[..24], 1).ok(),
        Some(Some(true))
    );
    let h: [u16; 2] = [0x3C00, 0xFC00];
    assert_eq!(
        stack_scanned(DType::F16, &[as_bytes(&h)], &mut out[..4], 1).unwrap(),
        Some(true)
    );
    assert_eq!(
        stack_scanned(DType::I16, &[as_bytes(&h)], &mut out[..4], 1).unwrap(),
        None
    );
}
