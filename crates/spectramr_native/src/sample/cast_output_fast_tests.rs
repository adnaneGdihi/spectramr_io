use super::super::super::core::dtype::DType;
use super::super::super::core::error::Error;
use super::super::super::core::half::F16;
use super::super::super::core::strided::View;
use super::super::cast_output::{CastNan, Out, cast_threads};

/// Past `PAR_MIN_BYTES` of int16 output, so 4 threads split it.
const N: usize = 700_000;

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain numbers, read only, copied out.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

/// Edge values and a spread over every magnitude the targets meet.
fn floats() -> Vec<f64> {
    let edges = [
        0.5, 1.5, 2.5, -0.5, -2.5, 32767.4, 32767.5, -32768.6, 65535.5, 7e4, -7e4, 1e-8, -0.0,
    ];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut v: Vec<f64> = (0..N - edges.len() - 2)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 10f64.powi((s % 12) as i32 - 5)
        })
        .collect();
    v.extend(edges);
    v.extend([f64::INFINITY, f64::NEG_INFINITY]);
    v
}

/// The same elements through the typed path (contiguous) and the element path (every other
/// element of a doubled buffer), at 1 and 4 threads.
fn both<S: Copy, D: Copy + Default + PartialEq + std::fmt::Debug>(
    src: &[S],
    dt: DType,
    affine: Option<(f64, f64)>,
    out: impl Fn(&mut [D]) -> Out<'_>,
) -> Result<Vec<D>, Error> {
    let item = std::mem::size_of::<S>();
    let dense = bytes(src);
    let wide: Vec<u8> = dense.chunks(item).flat_map(|e| [e, e].concat()).collect();
    let typed = View::contiguous(&dense, vec![src.len()], item)?;
    let strided = View::new(&wide, 0, vec![src.len()], vec![2 * item as isize], item)?;
    let mut want = vec![D::default(); src.len()];
    cast_threads(
        &strided,
        dt,
        false,
        out(&mut want),
        affine,
        Some(CastNan::Raise),
        1,
    )?;
    for threads in [1, 4] {
        let mut got = vec![D::default(); src.len()];
        cast_threads(
            &typed,
            dt,
            false,
            out(&mut got),
            affine,
            Some(CastNan::Raise),
            threads,
        )?;
        assert!(bytes(&got) == bytes(&want), "{dt:?} at {threads} threads");
    }
    Ok(want)
}

fn every_target<S: Copy>(src: &[S], dt: DType) {
    for a in [None, Some((0.37, -12.5)), Some((1.0, 0.0))] {
        both(src, dt, a, |d: &mut [f32]| Out::F32(d)).unwrap();
        both(src, dt, a, |d: &mut [F16]| Out::F16(d)).unwrap();
        for r in [
            both(src, dt, a, |d: &mut [i16]| Out::I16(d)).map(drop),
            both(src, dt, a, |d: &mut [u16]| Out::U16(d)).map(drop),
        ] {
            // Refused before either path runs: a bound the integer source cannot hold; a NaN.
            let refused = |e: &Error| match e {
                Error::Overflow(_) => true,
                Error::Value(m) => m.starts_with("NaN has no"),
                _ => false,
            };
            assert!(r.as_ref().map_or_else(refused, |()| true), "{dt:?}: {r:?}");
        }
    }
}

#[test]
fn the_typed_path_equals_the_element_path_for_every_pair_at_1_and_4_threads() {
    let f = floats();
    let mut with_nan = f.clone();
    with_nan[N / 3] = f64::NAN;
    for v in [&f, &with_nan] {
        every_target(v, DType::F64);
        let f32s: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        every_target(&f32s, DType::F32);
    }
    macro_rules! ints {
        ($($t:ty => $d:ident),*) => {$(
            let v: Vec<$t> = f.iter().map(|&x| (x * 1e3) as i64 as $t).collect();
            every_target(&v, DType::$d);
        )*};
    }
    ints!(i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32, i64 => I64,
          u64 => U64);
}

#[test]
fn a_nan_raises_the_element_path_message_at_any_thread_count() {
    let mut f = floats();
    f[N - 5] = f64::NAN;
    let dense = bytes(&f);
    let view = View::contiguous(&dense, vec![N], 8).unwrap();
    for threads in [1, 4] {
        let mut out = vec![0i16; N];
        let e = cast_threads(
            &view,
            DType::F64,
            false,
            Out::I16(&mut out),
            None,
            Some(CastNan::Raise),
            threads,
        );
        assert!(matches!(e, Err(Error::Value(m)) if m.starts_with("NaN has no int16")));
    }
}

#[test]
fn an_unaligned_view_takes_the_element_path_and_agrees() {
    let f: Vec<f64> = floats().into_iter().take(1000).collect();
    let mut shifted = vec![0u8];
    shifted.extend(bytes(&f));
    let view = View::new(&shifted, 1, vec![f.len()], vec![8], 8).unwrap();
    let mut got = vec![0i16; f.len()];
    cast_threads(
        &view,
        DType::F64,
        false,
        Out::I16(&mut got),
        None,
        Some(CastNan::Raise),
        4,
    )
    .unwrap();
    let want = both(&f, DType::F64, None, |d: &mut [i16]| Out::I16(d)).unwrap();
    assert_eq!(got, want);
}
