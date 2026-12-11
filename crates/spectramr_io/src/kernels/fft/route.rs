//! Which library computes a centred FFT: the one routing table of the FFT backend.
//!
//! Under the `rust` backend (`kernels::backend`) every transform is the in-crate one. Under the
//! MKL backend a transform goes to MKL DFTI only when its transformed lengths are listed below for
//! the node's instruction set. The lists are the shapes where DFTI beat the in-crate transform by
//! at least 10% at 1, 4 and 8 threads in `l6_bench fft` (complex64, interleaved, median of 7;
//! Sabine gen9 E5-2680 v4 for AVX2, gen10 Xeon Gold 6148 for AVX-512, 2026-12-11), and by at
//! least 5% at 1 thread in a repeat job. An unlisted length stays on Rust: DFTI lost on
//! power-of-two 1-D lengths (0.75-0.98x) and on lengths with a factor of 17 or 2·5·23 (0.6-0.8x).
//! The choice never depends on the thread count, so a shape takes one path on one node family.

use super::super::super::core::error::Result;
use super::super::backend;
use super::{Dir, FftReal};
use num_complex::Complex;

/// The provenance text of the table.
pub const DESCRIPTION: &str = "mkl dfti for the listed trailing 1-D lengths and 2-D planes of \
     the node's instruction set (kernels/fft/route.rs, measured 2026-12-11); else rust";

const D1_AVX2: &[usize] = &[182, 260, 368, 416];
const D1_AVX512: &[usize] = &[182, 218, 260, 368, 416];
const D2_COMMON: &[[usize; 2]] = &[
    [128, 128],
    [160, 160],
    [182, 218],
    [200, 200],
    [210, 210],
    [224, 224],
    [240, 240],
    [256, 256],
    [260, 260],
    [280, 280],
    [288, 288],
    [336, 336],
    [352, 352],
    [360, 360],
    [384, 384],
    [400, 400],
    [448, 448],
    [512, 512],
    [640, 320],
    [640, 368],
];
/// AVX-512 nodes only (gen9 measured 1.01-1.06x for 320x320, inside its noise band).
const D2_AVX512: &[[usize; 2]] = &[[192, 192], [320, 320]];

/// Whether the node has AVX-512F, which selects the table.
pub fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The table's answer for transformed lengths `lens` that are the trailing axes.
pub fn in_table(lens: &[usize]) -> bool {
    in_table_for(lens, wide())
}

fn in_table_for(lens: &[usize], wide: bool) -> bool {
    match *lens {
        [n] => if wide { D1_AVX512 } else { D1_AVX2 }.contains(&n),
        [h, w] => D2_COMMON.contains(&[h, w]) || (wide && D2_AVX512.contains(&[h, w])),
        _ => false,
    }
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
    fn the_table_lists_only_measured_wins() {
        for wide in [false, true] {
            assert!(in_table_for(&[256, 256], wide));
            assert!(in_table_for(&[640, 368], wide));
            assert!(in_table_for(&[182], wide));
            assert!(!in_table_for(&[256], wide), "1-D powers of two lost");
            assert!(
                !in_table_for(&[368, 640], wide),
                "orientation is part of the shape"
            );
            assert!(!in_table_for(&[218, 170], wide));
            assert!(!in_table_for(&[640, 640], wide));
            assert!(!in_table_for(&[4, 4, 4], wide));
            assert!(!in_table_for(&[], wide));
        }
        assert!(!in_table_for(&[320, 320], false));
        assert!(in_table_for(&[320, 320], true));
        assert!(!in_table_for(&[218], false));
        assert!(in_table_for(&[218], true));
        // Every listed length is even, which the centring modulation needs.
        let all = D1_AVX512
            .iter()
            .chain(D2_COMMON.iter().chain(D2_AVX512).flatten());
        assert!(all.into_iter().all(|n| n % 2 == 0));
    }
}
