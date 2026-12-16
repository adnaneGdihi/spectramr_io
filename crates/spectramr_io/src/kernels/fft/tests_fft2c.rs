//! [`fft2c`] on `(C, H, W, D)` in place against the permute path it replaced (`(C, D, H, W)`
//! planes, axes 2 and 3, permuted back): bitwise, above the parallel threshold, at 1 and 4 threads.

use super::super::math::permute::permute_threads;
use super::tests_ref::noise;
use super::{Conv, Dir, FftReal, fft2c, fft2c_into, transform_threads};
use num_complex::Complex;

fn by_planes<T: FftReal>(
    x: &[Complex<T>],
    [c, h, w, d]: [usize; 4],
    dir: Dir,
    t: usize,
) -> Vec<Complex<T>> {
    let mut p = x.to_vec();
    permute_threads(x, &[c, h, w, d], &[0, 3, 1, 2], &mut p, t).unwrap();
    transform_threads(None, &mut p, &[c, d, h, w], &[2, 3], dir, Conv::Centred, t).unwrap();
    let mut out = p.clone();
    permute_threads(&p, &[c, d, h, w], &[0, 2, 3, 1], &mut out, t).unwrap();
    out
}

fn same<T: FftReal>(x: Vec<Complex<T>>, dims: [usize; 4], bits: impl Fn(T) -> u64) {
    let [_, h, w, d] = dims;
    for dir in [Dir::Forward, Dir::Inverse] {
        for t in [1, 4] {
            let want = by_planes(&x, dims, dir, t);
            let mut got = x.clone();
            fft2c(&mut got, (h, w, d), dir, t).unwrap();
            // The (C, H, W, D) call with D kept as an axis, CoilCombine's former form.
            let mut kept = x.clone();
            transform_threads(None, &mut kept, &dims, &[1, 2], dir, Conv::Centred, t).unwrap();
            // The out-of-place form `coils::kspace::fft_hw(Some(x))` used before it folded in here.
            let mut moved = vec![Complex::new(T::ZERO, T::ZERO); x.len()];
            transform_threads(Some(&x), &mut moved, &dims, &[1, 2], dir, Conv::Centred, t).unwrap();
            let mut into = vec![Complex::new(T::ZERO, T::ZERO); x.len()];
            fft2c_into(&x, &mut into, (h, w, d), dir, t).unwrap();
            let b = |v: &[Complex<T>]| -> Vec<(u64, u64)> {
                v.iter().map(|z| (bits(z.re), bits(z.im))).collect()
            };
            assert!(b(&want) == b(&got), "{dims:?} {dir:?} threads={t}");
            assert!(
                b(&kept) == b(&got),
                "{dims:?} {dir:?} threads={t} (axis D kept)"
            );
            assert!(
                b(&moved) == b(&got),
                "{dims:?} {dir:?} threads={t} (out of place)"
            );
            assert!(
                b(&into) == b(&got),
                "{dims:?} {dir:?} threads={t} (fft2c_into)"
            );
        }
    }
}

#[test]
fn in_place_fft2c_is_the_permute_path_bitwise() {
    // complex64 (C, H, W, D) of 1.6 to 4.4 MiB, odd and even planes; then small ones, inline.
    for (i, dims) in [
        [8, 128, 97, 2],
        [4, 96, 81, 3],
        [16, 128, 96, 1],
        [3, 7, 5, 1],
        [1, 9, 6, 2],
        [3, 8, 7, 3],
    ]
    .into_iter()
    .enumerate()
    {
        let x = noise(900 + i as u64, dims.iter().product());
        let x32: Vec<Complex<f32>> = x
            .iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();
        same(x32, dims, |v: f32| u64::from(v.to_bits()));
        same(x, dims, f64::to_bits);
    }
}
