use super::super::core::error::Error;
use super::super::kernels::fft::Dir;
use super::kspace::{Pairing, coil_rss, fft_hw, kspace_rss, rss_to_kspace};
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
fn fft_hw_round_trips_and_reads_out_of_place() {
    let s = [2, 4, 6, 3];
    let x = ramp(144, 0.5);
    let mut k = vec![C::default(); x.len()];
    fft_hw(Some(&x), &mut k, &s, Dir::Forward, 1).unwrap();
    fft_hw(None, &mut k, &s, Dir::Inverse, 2).unwrap();
    for (a, b) in k.iter().zip(&x) {
        assert!((a - b).norm() < 1e-12);
    }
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
    fft_hw(None, &mut want, &shape, Dir::Forward, 1).unwrap();
    assert!(k.iter().zip(&want).all(|(a, b)| (a - b).norm() < 1e-12));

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

#[test]
fn kspace_rss_of_one_coil_is_the_transform_of_its_magnitude() {
    let s = [1, 4, 6, 1];
    let k = ramp(24, 2.0);
    let (got, shape) = kspace_rss(&k, s, Pairing::SliceInterleave, 1).unwrap();
    assert_eq!(shape, s);
    let mut img = vec![C::default(); 24];
    fft_hw(Some(&k), &mut img, &s, Dir::Inverse, 1).unwrap();
    let mut want: Vec<C> = img.iter().map(|z| C::new(z.norm(), 0.0)).collect();
    fft_hw(None, &mut want, &s, Dir::Forward, 1).unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).norm() < 1e-12));
}
