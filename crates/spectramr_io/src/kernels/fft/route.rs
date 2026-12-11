//! Which library computes a centred FFT: the one routing table of the FFT backend.
//!
//! Under the `rust` backend (`kernels::backend`) every transform is the in-crate one. Under the
//! MKL backend a transform goes to MKL DFTI only when its shape class is in the static table
//! below, measured once on the cluster nodes (Sabine gen9 E5-2680 v4 and gen10 Xeon Gold) and
//! frozen here; never a run-time timing, so a shape always takes the same path.
//! Shape class: the transformed axes are the trailing one or two (no untransformed axis after
//! them), every length is even, and every length's largest prime factor is at most the table's
//! bound for that dimensionality and instruction set.

use super::super::super::core::error::Result;
use super::super::backend;
use super::{Dir, FftReal};
use num_complex::Complex;

/// The provenance text of the table.
pub const DESCRIPTION: &str = "mkl dfti when the trailing 1-2 axes are all even with largest \
     prime factor <= table bound (1-D 7, 2-D 7); else rust";

/// Largest prime factor allowed per (dimensions - 1), for AVX2 nodes and AVX-512 nodes.
const BOUND_AVX2: [usize; 2] = [7, 7];
const BOUND_AVX512: [usize; 2] = [7, 7];

fn largest_prime(mut n: usize) -> usize {
    let mut p = 2;
    let mut big = 1;
    while p * p <= n {
        while n.is_multiple_of(p) {
            big = p;
            n /= p;
        }
        p += 1;
    }
    if n > 1 { n } else { big }
}

fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The table's answer for transformed lengths `lens` that are the trailing axes.
pub fn in_table(lens: &[usize]) -> bool {
    if !(1..=2).contains(&lens.len()) || lens.iter().any(|&n| n < 2 || !n.is_multiple_of(2)) {
        return false;
    }
    let bound = if wide() { BOUND_AVX512 } else { BOUND_AVX2 }[lens.len() - 1];
    lens.iter().all(|&n| largest_prime(n) <= bound)
}

/// Whether this centred transform runs on MKL. Raises when MKL was required and cannot open,
/// whatever the shape, so a missing library is never hidden by a shape that happened to route.
pub fn to_mkl(shape: &[usize], axes: &[usize]) -> Result<bool> {
    if !backend::use_mkl()? {
        return Ok(false);
    }
    let last = axes[axes.len() - 1];
    let consecutive = axes.windows(2).all(|w| w[1] == w[0] + 1);
    Ok(last + 1 == shape.len() && consecutive && in_table(&shape[axes[0]..]))
}

#[cfg(feature = "mkl")]
pub fn run_mkl<T: FftReal>(
    src: Option<&[Complex<T>]>,
    dst: &mut [Complex<T>],
    lens: &[usize],
    dir: Dir,
    threads: usize,
) -> Result<()> {
    super::super::mkl::dft::centred(src, dst, lens, dir, threads)
}

#[cfg(not(feature = "mkl"))]
pub fn run_mkl<T: FftReal>(
    _: Option<&[Complex<T>]>,
    _: &mut [Complex<T>],
    _: &[usize],
    _: Dir,
    _: usize,
) -> Result<()> {
    Err(super::super::super::core::error::Error::MklUnavailable(
        "this build has no `mkl` feature".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_refuses_odd_and_rough_lengths() {
        assert_eq!(largest_prime(218), 109);
        assert_eq!(largest_prime(256), 2);
        assert_eq!(largest_prime(368), 23);
        assert_eq!(largest_prime(1), 1);
        assert!(in_table(&[256, 256]));
        assert!(in_table(&[320]));
        assert!(!in_table(&[255, 256]));
        assert!(!in_table(&[218, 170]));
        assert!(!in_table(&[4, 4, 4]));
    }
}
