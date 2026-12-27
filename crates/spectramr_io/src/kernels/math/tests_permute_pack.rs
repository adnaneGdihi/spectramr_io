//! The packed transposes (`permute_pack.rs`) against a plain loop, bit for bit: every element type
//! and a set of casts over random bit patterns (NaN payloads included), extents that are not
//! multiples of a register or a block, extents of 1, empty arrays, every order of four axes, and
//! 1..7 threads.

use super::super::super::core::dtype::{Sample, as_bytes, cast};
use super::super::super::core::half::F16;
use super::super::super::core::shape::{advance, c_strides};
use super::super::simd::Job;
use super::permute::{permute_map_threads, permute_threads};
use super::permute_pack::{Four, packs, tiles};
use num_complex::Complex;

const THREADS: [usize; 4] = [1, 2, 3, 7];

/// `n` elements of random bits.
fn noise<S: Sample>(n: usize) -> Vec<S> {
    let n_words = (n * size_of::<S>()).div_ceil(8) as u64;
    let words: Vec<u64> = (1..=n_words)
        .map(|i| {
            let x = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            (x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        })
        .collect();
    cast::<S>(as_bytes(&words), n).unwrap().to_vec()
}

/// `f(src).permute(p)`, one element at a time.
fn plain<S: Copy, D>(src: &[S], shape: &[usize], p: &[usize], f: impl Fn(S) -> D) -> Vec<D> {
    let st = c_strides(shape);
    let out: Vec<usize> = p.iter().map(|&a| shape[a]).collect();
    let mut i = vec![0; p.len()];
    (0..src.len())
        .map(|_| {
            let at: usize = i.iter().zip(p).map(|(i, &a)| i * st[a]).sum();
            advance(&mut i, &out);
            f(src[at])
        })
        .collect()
}

fn check<S, D>(shape: &[usize], p: &[usize], f: impl Fn(S) -> D + Sync + Copy)
where
    S: Sample + Send + Sync,
    D: Sample + Send + Sync,
{
    let src = noise::<S>(shape.iter().product());
    let want = plain(&src, shape, p, f);
    for t in THREADS {
        let mut got = noise::<D>(src.len());
        permute_map_threads(&src, shape, p, &mut got, f, t).unwrap();
        let name = std::any::type_name::<(S, D)>();
        assert!(
            as_bytes(&got) == as_bytes(&want),
            "{name} {shape:?} {p:?} t={t}"
        );
    }
}

/// The copy of `S`, through both entries.
fn check_copy<S: Sample + Send + Sync>(shape: &[usize], p: &[usize]) {
    check::<S, S>(shape, p, |v| v);
    let src = noise::<S>(shape.iter().product());
    let mut got = noise::<S>(src.len());
    permute_threads(&src, shape, p, &mut got, 1).unwrap();
    assert!(as_bytes(&got) == as_bytes(&plain(&src, shape, p, |v| v)));
}

/// Reversals large enough to be packed: whole registers and blocks, neither, and a last output axis
/// shorter than a tile (the flattened suffix).
const REVERSED: [[usize; 3]; 5] = [
    [64, 128, 136],
    [61, 131, 139],
    [259, 67, 65],
    [5, 263, 811],
    [1, 1031, 1027],
];

#[test]
fn every_element_type_matches_a_plain_loop() {
    for s in REVERSED {
        check_copy::<u8>(&s, &[2, 1, 0]);
        check_copy::<i16>(&s, &[2, 1, 0]);
        check_copy::<F16>(&s, &[2, 1, 0]);
        check_copy::<[u8; 2]>(&s, &[2, 1, 0]);
        check_copy::<i32>(&s, &[2, 1, 0]);
        check_copy::<f32>(&s, &[2, 1, 0]);
        check_copy::<f64>(&s, &[2, 1, 0]);
        check_copy::<Complex<f32>>(&s, &[2, 1, 0]);
        check_copy::<Complex<f64>>(&s, &[2, 1, 0]);
    }
}

#[test]
fn casts_match_a_plain_loop() {
    for s in REVERSED {
        check::<i16, f32>(&s, &[2, 1, 0], f32::from);
        check::<u16, f64>(&s, &[2, 1, 0], f64::from);
        check::<u8, f32>(&s, &[2, 1, 0], f32::from);
        check::<i32, f32>(&s, &[2, 1, 0], |v| v as f32);
        check::<i64, f32>(&s, &[2, 1, 0], |v| v as f32);
        check::<f32, i16>(&s, &[2, 1, 0], |v| v as i16);
    }
}

#[test]
fn every_order_of_four_axes_matches_a_plain_loop() {
    for shape in [[17, 9, 70, 51], [40, 1, 130, 101], [33, 36, 8, 64]] {
        for n in 0..256 {
            let p = [n & 3, n >> 2 & 3, n >> 4 & 3, n >> 6];
            if (0..4).all(|a| p.contains(&a)) {
                check::<i16, f32>(&shape, &p, f32::from);
                check_copy::<f32>(&shape, &p);
                check_copy::<Complex<f32>>(&shape, &p);
            }
        }
    }
}

#[test]
fn small_and_empty_arrays_match_a_plain_loop() {
    for s in [
        [33, 64, 64],
        [7, 9, 11],
        [1, 1, 1],
        [1, 5, 1],
        [0, 64, 64],
        [64, 0, 3],
    ] {
        check::<i16, f32>(&s, &[2, 1, 0], f32::from);
        check_copy::<Complex<f32>>(&s, &[2, 1, 0]);
    }
}

#[test]
fn large_transposes_are_packed_and_the_others_are_not() {
    let packed = packs;
    assert!(packed((256, 176), 176 * 256 * 256));
    assert!(packed((512, 24 * 512), 24 * 512 * 512));
    assert!(!packed((64, 33), 33 * 64 * 64), "below the size");
    assert!(!packed((65_536, 16), 1 << 20), "a last axis of half a tile");
    assert!(!packed((16, 65_536), 1 << 20), "a `q` of half a tile");
}

/// The registers of a CPU without AVX2, which `simd::run` does not take on the test machine.
#[test]
fn the_portable_registers_give_the_same_transpose() {
    let (cols, rows) = (40, 24);
    let a = noise::<f32>(cols * rows);
    let (mut got, mut want) = (vec![0f32; a.len()], vec![0f32; a.len()]);
    tiles(&a, &mut want, (cols, rows), (0..cols, 0..rows));
    let b = &mut got[..];
    Four {
        a: &a,
        b,
        cols,
        rows,
    }
    .run::<[f32; 8]>();
    assert!(as_bytes(&got) == as_bytes(&want));
}
