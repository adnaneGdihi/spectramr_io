use super::super::core::error::Error;
use super::super::kernels::fft::{Dir, fft2c};
use super::kspace::{
    Pairing, coil_rss, kspace_rss, phase_reference_rss, reference_coils, rss_to_kspace,
};
use num_complex::Complex;

type C = Complex<f64>;

fn ramp(n: usize, seed: f64) -> Vec<C> {
    (0..n)
        .map(|i| {
            let x = i as f64 + seed;
            C::new((0.7 * x).sin(), (1.3 * x).cos())
        })
        .collect()
}

#[test]
fn coil_rss_is_the_root_of_the_coil_power_plus_eps() {
    let x = [
        C::new(3.0, 0.0),
        C::new(0.0, 1.0),
        C::new(4.0, 0.0),
        C::new(0.0, 2.0),
    ];
    assert_eq!(coil_rss(&x, 2, 0.0, 1).unwrap(), vec![5.0, 5f64.sqrt()]);
    assert_eq!(coil_rss(&x, 2, 11.0, 1).unwrap(), vec![6.0, 4.0]);
    assert!(coil_rss::<C>(&[], 0, 0.0, 1).unwrap().is_empty());
}

#[test]
fn even_slices_pair_under_the_owners_rule_and_stay_under_zero_imag() {
    let (h, w) = (4, 6);
    let r: Vec<f64> = (0..h * w * 2)
        .map(|i| (i as f64 * 0.37).sin().abs())
        .collect();
    let s = [1, h, w, 2];
    let (k, shape) = rss_to_kspace(r.clone(), s, Pairing::SliceInterleave, 1).unwrap();
    assert_eq!(shape, [1, h, w, 1]);
    let mut want: Vec<C> = r
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| C::new(a, b))
        .collect();
    fft2c(&mut want, (shape[1], shape[2], shape[3]), Dir::Forward, 1).unwrap();
    assert!(
        k.iter()
            .zip(&want)
            .all(|(a, b)| crate::kernels::math::exact::cabs(a - b) < 1e-12)
    );

    let (z, shape) = rss_to_kspace(r.clone(), s, Pairing::ZeroImag, 1).unwrap();
    assert_eq!(shape, [1, h, w, 2]);
    let (odd, odd_shape) = rss_to_kspace(
        r[..h * w].to_vec(),
        [1, h, w, 1],
        Pairing::SliceInterleave,
        1,
    )
    .unwrap();
    assert_eq!(odd_shape, [1, h, w, 1]);
    assert_eq!(z.len(), 2 * odd.len());
}

#[test]
fn the_owners_pairing_on_a_width_of_two_is_refused_and_unknown_names_raise() {
    let e = rss_to_kspace(vec![1.0f64; 8], [1, 2, 2, 2], Pairing::SliceInterleave, 1);
    assert!(matches!(e, Err(Error::Unsupported(_))));
    assert!(Pairing::parse("zero_imag").is_ok());
    assert!(matches!(Pairing::parse("pairs"), Err(Error::Value(_))));
}

/// `(S, C, 2, 2)` k-space whose coil `c` of slice `s` is constant `amp(s, c) * j^c`.
fn coils(s: usize, c: usize, amp: impl Fn(usize, usize) -> f64) -> Vec<C> {
    (0..s * c * 4)
        .map(|i| C::new(0.0, 1.0).powu((i / 4 % c) as u32) * amp(i / (4 * c), i / 4 % c))
        .collect()
}

#[test]
fn the_reference_is_each_slices_most_energetic_coil_with_ties_to_the_lowest() {
    let k = coils(3, 3, |s, c| match (s, c) {
        (0, 2) | (1, 1) => 2.0,
        (2, _) => 1.5,
        _ => 1.0,
    });
    assert_eq!(reference_coils(&k, [3, 3, 2, 2]).unwrap(), vec![2, 1, 0]);
    let mut nan = coils(1, 3, |_, _| 1.0);
    nan[8] = C::new(f64::NAN, 0.0);
    assert_eq!(reference_coils(&nan, [1, 3, 2, 2]).unwrap(), vec![2]);
}

#[test]
fn a_reference_of_the_wrong_shape_is_refused() {
    let k = coils(2, 3, |_, _| 1.0);
    assert!(matches!(
        reference_coils(&k, [2, 3, 2, 3]),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        reference_coils::<f64>(&[], [0, 0, 2, 2]),
        Err(Error::Value(_))
    ));
    for refs in [&[0][..], &[0, 1, 2], &[0, 3]] {
        let e = phase_reference_rss(&k, [2, 3, 2, 2], refs, 1);
        assert!(
            matches!(e, Err(Error::Value(m)) if m.contains("ref_coils")),
            "{refs:?}"
        );
    }
    let e = phase_reference_rss(&k[..20], [2, 3, 2, 2], &[0, 0], 1);
    assert!(matches!(e, Err(Error::Value(_))));
}

#[test]
fn each_slice_carries_the_phase_of_its_own_reference_coil() {
    // Equal coils tie, so a single whole-tensor reference would put slice 1 at coil 0's phase.
    let k = coils(2, 2, |_, _| 1.0);
    let mut img = phase_reference_rss(&k, [2, 2, 2, 2], &[0, 1], 1).unwrap();
    fft2c(&mut img, (2, 2, 1), Dir::Inverse, 1).unwrap();
    let mut coil = k.clone();
    fft2c(&mut coil, (2, 2, 1), Dir::Inverse, 1).unwrap();
    let mut checked = 0;
    for (i, z) in img.iter().enumerate() {
        let r = coil[(i / 4) * 12 + i % 4];
        if crate::kernels::math::exact::cabs(r) > 1e-9 {
            assert!((z.arg() - r.arg()).abs() < 1e-12, "{i}");
            assert!(
                (crate::kernels::math::exact::cabs(*z) - (2.0 * r.norm_sqr()).sqrt()).abs() < 1e-9,
                "{i}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 2);
}

#[test]
fn kspace_rss_of_one_coil_is_the_transform_of_its_magnitude() {
    let s = [1, 4, 6, 1];
    let k = ramp(24, 2.0);
    let (got, shape) = kspace_rss(&k, s, Pairing::SliceInterleave, 1).unwrap();
    assert_eq!(shape, s);
    let mut img = k.clone();
    fft2c(&mut img, (4, 6, 1), Dir::Inverse, 1).unwrap();
    let mut want: Vec<C> = img
        .iter()
        .map(|z| C::new(crate::kernels::math::exact::cabs(*z), 0.0))
        .collect();
    fft2c(&mut want, (4, 6, 1), Dir::Forward, 1).unwrap();
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| crate::kernels::math::exact::cabs(a - b) < 1e-12)
    );
}
