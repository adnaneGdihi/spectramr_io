use super::*;

#[test]
fn centred_fit_keeps_the_centre_sample_for_both_parities() {
    for (n, m) in [(9, 4), (8, 5), (4, 9), (5, 8), (7, 7)] {
        let (src, dst) = centred(n, m);
        assert_eq!(src.len(), dst.len());
        assert_eq!(dst.start + (n / 2 - src.start), m / 2, "{n} -> {m}");
    }
}

#[test]
fn remap_is_the_identity_and_rounds_ties_to_even() {
    let s = [true, false, true, true];
    assert_eq!(remap(&s, 4), s);
    // 4 -> 8: positions (j - 4)/2 + 2 = 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5 -> 0, 0, 1, 2, 2, 2, 3, 4.
    let got = remap(&s, 8);
    assert_eq!(got, [true, true, false, true, true, true, true, false]);
}

#[test]
fn a_real_array_and_a_bad_size_raise() {
    let a = Array::owned(&[1, 4, 4, 1], vec![0.0f32; 16]).unwrap();
    assert!(crop_or_pad_kspace(a, [4, 4]).is_err());
    assert!(target(&[4]).is_err());
    assert!(target(&[0, 4]).is_err());
}
