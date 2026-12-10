//! `held_permuted` against its two-pass reference (`held` to `via` when given, `held` to the target,
//! then a permutation): the bytes of every source dtype, `via`, target dtype and permutation.

use super::super::super::core::dtype::DType;
use super::super::super::core::half::F16;
use super::super::super::kernels::math::permute::permute_bytes;
use super::super::super::sample::Array;
use super::{held, held_permuted};

const SHAPE: [usize; 4] = [3, 5, 34, 2];
const PERMS: [[usize; 4]; 4] = [[0, 1, 2, 3], [3, 0, 1, 2], [0, 3, 2, 1], [2, 1, 3, 0]];

/// Values that are not float32 values where the type allows (odd integers above 2^24).
fn source(dt: DType) -> Array<'static> {
    let n: usize = SHAPE.iter().product();
    let big = |i: usize| (1i64 << 25) + 2 * i as i64 + 1;
    match dt {
        DType::U8 => Array::owned(&SHAPE, (0..n).map(|i| i as u8).collect()),
        DType::I8 => Array::owned(&SHAPE, (0..n).map(|i| i as i8).collect()),
        DType::I16 => Array::owned(&SHAPE, (0..n).map(|i| i as i16 - 300).collect()),
        DType::U16 => Array::owned(&SHAPE, (0..n).map(|i| i as u16 * 7).collect()),
        DType::I32 => Array::owned(&SHAPE, (0..n).map(|i| -big(i) as i32).collect()),
        DType::U32 => Array::owned(&SHAPE, (0..n).map(|i| big(i) as u32).collect()),
        DType::I64 => Array::owned(&SHAPE, (0..n).map(|i| big(i) << 20).collect()),
        DType::U64 => Array::owned(&SHAPE, (0..n).map(|i| (big(i) as u64) << 30).collect()),
        DType::F16 => Array::owned(
            &SHAPE,
            (0..n).map(|i| F16::from_f32(i as f32 / 3.0)).collect(),
        ),
        DType::F32 => Array::owned(&SHAPE, (0..n).map(|i| i as f32 / 3.0 + 1e5).collect()),
        DType::F64 => Array::owned(&SHAPE, (0..n).map(|i| i as f64 / 3.0 + 1e9).collect()),
        d => panic!("{d:?}"),
    }
    .unwrap()
}

fn two_pass(a: Array<'static>, via: Option<DType>, to: DType, perm: &[usize]) -> Vec<u8> {
    let a = match via {
        Some(v) => held(a, v).unwrap(),
        None => a,
    };
    let x = held(a, to).unwrap();
    let out_shape: Vec<usize> = perm.iter().map(|&p| SHAPE[p]).collect();
    let mut out = Array::zeros_of(to, &out_shape).unwrap();
    permute_bytes(
        x.bytes(),
        to.size(),
        &SHAPE,
        perm,
        out.bytes_mut().unwrap(),
        1,
    )
    .unwrap();
    out.bytes().to_vec()
}

#[test]
fn one_pass_matches_cast_then_permute_for_every_dtype() {
    let sources = [
        DType::U8,
        DType::I8,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::F16,
        DType::F32,
        DType::F64,
    ];
    for dt in sources {
        for to in [DType::F16, DType::F32, DType::F64] {
            for via in [None, Some(DType::F32), Some(DType::F64)] {
                for perm in PERMS {
                    let got = held_permuted(source(dt), via, to, &perm).unwrap();
                    let want_shape: Vec<usize> = perm.iter().map(|&p| SHAPE[p]).collect();
                    assert_eq!(got.shape(), &want_shape[..]);
                    assert_eq!(got.dtype(), to);
                    let want = two_pass(source(dt), via, to, &perm);
                    assert_eq!(
                        got.bytes(),
                        &want[..],
                        "{dt:?} -> {to:?} via {via:?} {perm:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_via_step_changes_the_bytes_where_it_rounds() {
    // An odd integer above 2^24 is not a float32 value: through float32 it rounds first.
    let id = [0, 1, 2, 3];
    let direct = held_permuted(source(DType::I32), None, DType::F64, &id).unwrap();
    let via = held_permuted(source(DType::I32), Some(DType::F32), DType::F64, &id).unwrap();
    assert_ne!(direct.bytes(), via.bytes());
    // The identity of a float64 array through float32 is still rounded.
    let f = held_permuted(source(DType::F64), Some(DType::F32), DType::F64, &id).unwrap();
    assert_ne!(f.bytes(), source(DType::F64).bytes());
}

#[test]
fn a_dtype_it_does_not_hold_raises() {
    let n: usize = SHAPE.iter().product();
    let c = Array::owned(&SHAPE, vec![num_complex::Complex::new(0f32, 0.0); n]).unwrap();
    let c2 = Array::owned(&SHAPE, vec![num_complex::Complex::new(0f32, 0.0); n]).unwrap();
    assert!(held_permuted(c, None, DType::F32, &[3, 0, 1, 2]).is_err());
    assert!(held_permuted(c2, None, DType::C64, &[3, 0, 1, 2]).is_err());
    assert!(held_permuted(source(DType::F32), None, DType::F32, &[0, 0, 1, 2]).is_err());
}
