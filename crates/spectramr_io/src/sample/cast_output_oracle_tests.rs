//! The kernel against the retired element path's arithmetic, kept here as the oracle: every value
//! widened to f64 (an i128 for integers), clipped with exact bounds, rounded by `round_ties_even`.
//! Contiguous, strided, unaligned and big-endian views, at 1 and 4 threads, must give its bytes.

use super::super::super::core::cast_kernel::Dst;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::Error;
use super::super::super::core::half::F16;
use super::super::super::core::strided::View;
use super::cast_threads;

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

/// One source value as the element path held it.
#[derive(Clone, Copy)]
enum Val {
    Int(i128),
    S(f32),
    D(f64),
}

fn oracle<D: Dst>(v: Val, affine: Option<(f64, f64)>, out: &mut [u8]) -> Result<(), Error> {
    let f64_of = |v| match v {
        Val::Int(i) => i as f64,
        Val::S(s) => f64::from(s),
        Val::D(d) => d,
    };
    let v = affine.map_or(v, |(s, o)| Val::D(f64_of(v) * s + o));
    let name = D::TARGET.name();
    match (name, D::TARGET.bounds()) {
        ("float32", _) => out.copy_from_slice(
            &match v {
                Val::Int(i) => i as f32,
                Val::S(s) => s,
                Val::D(d) => d as f32,
            }
            .to_ne_bytes(),
        ),
        ("float16", _) => out.copy_from_slice(
            &match v {
                Val::Int(i) => F16::from_f32(i as f32),
                Val::S(s) => F16::from_f32_numpy(s),
                Val::D(d) => F16::from_f64_numpy(d),
            }
            .0
            .to_ne_bytes(),
        ),
        (_, Some((lo, hi))) => {
            let i = match v {
                Val::Int(i) => i.clamp(lo, hi),
                _ if f64_of(v).is_nan() => return Err(Error::Value(format!("NaN has no {name}"))),
                _ => f64_of(v).clamp(lo as f64, hi as f64).round_ties_even() as i128,
            };
            match name {
                "int16" => out.copy_from_slice(&(i as i16).to_ne_bytes()),
                _ => out.copy_from_slice(&(i as u16).to_ne_bytes()),
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// numpy before 2.5 (owner ruling 2026-12-19): an unscaled integer source raises on the first
/// target bound, `lo` then `hi`, that its dtype cannot hold; nothing is cast.
fn oracle_all<D: Dst>(
    vals: &[Val],
    src: DType,
    affine: Option<(f64, f64)>,
) -> Result<Vec<u8>, Error> {
    if let (None, Some((lo, hi)), Some((smin, smax))) =
        (affine, D::TARGET.bounds(), src.int_range())
    {
        for b in [lo, hi] {
            if b < smin || b > smax {
                let name = src.name();
                return Err(Error::Overflow(format!(
                    "Python integer {b} out of bounds for {name}"
                )));
            }
        }
    }
    let size = std::mem::size_of::<D>();
    let mut want = vec![0u8; vals.len() * size];
    for (&v, o) in vals.iter().zip(want.chunks_exact_mut(size)) {
        oracle::<D>(v, affine, o)?;
    }
    Ok(want)
}

fn kernel<D: Dst>(
    view: &View,
    dt: DType,
    big: bool,
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Result<Vec<D>, Error> {
    let mut got = vec![D::default(); view.len()];
    cast_threads(view, dt, big, &mut got, affine, threads).map(|()| got)
}

fn agree<D: Dst>(got: Result<Vec<D>, Error>, want: &Result<Vec<u8>, Error>, what: &str) {
    match (got, want) {
        (Ok(g), Ok(w)) => assert!(bytes(&g) == *w, "{what} -> {}", D::TARGET.name()),
        (Err(Error::Value(g)), Err(Error::Value(w))) => assert!(g.starts_with(w.as_str()), "{g}"),
        (Err(Error::Overflow(g)), Err(Error::Overflow(w))) => assert_eq!(g, *w),
        (g, w) => panic!(
            "{what} -> {}: {:?} vs {:?}",
            D::TARGET.name(),
            g.map(drop),
            w.as_ref().map(drop)
        ),
    }
}

/// The non-contiguous views run on this many trailing values (the edges and infinities are last).
const TAIL: usize = 20_000;

fn against_oracle<D: Dst>(
    vals: &[Val],
    dense: &[u8],
    item: usize,
    dt: DType,
    affine: Option<(f64, f64)>,
) {
    let n = vals.len();
    let what = format!("{dt:?} affine {affine:?}");
    let want = oracle_all::<D>(vals, dt, affine);
    let whole = View::contiguous(dense, vec![n], item).unwrap();
    for threads in [1, 4] {
        agree::<D>(kernel(&whole, dt, false, affine, threads), &want, &what);
    }
    let k = n.min(TAIL);
    let (vals, dense) = (&vals[n - k..], &dense[(n - k) * item..]);
    let want = oracle_all::<D>(vals, dt, affine);
    let wide: Vec<u8> = dense.chunks(item).flat_map(|e| [e, e].concat()).collect();
    let shifted: Vec<u8> = [&[0u8][..], dense].concat();
    let be: Vec<u8> = dense
        .chunks(item)
        .flat_map(|e| e.iter().rev().copied())
        .collect();
    let views = [
        (
            View::new(&wide, 0, vec![k], vec![2 * item as isize], item).unwrap(),
            false,
            "strided",
        ),
        (
            View::new(&shifted, 1, vec![k], vec![item as isize], item).unwrap(),
            false,
            "unaligned",
        ),
        (
            View::contiguous(&be, vec![k], item).unwrap(),
            true,
            "big-endian",
        ),
    ];
    for (view, big, how) in &views {
        for threads in [1, 4] {
            agree::<D>(
                kernel(view, dt, *big, affine, threads),
                &want,
                &format!("{what} {how}"),
            );
        }
    }
}

fn every_target(vals: &[Val], dense: &[u8], item: usize, dt: DType) {
    for a in [None, Some((0.37, -12.5)), Some((1.0, 0.0))] {
        against_oracle::<f32>(vals, dense, item, dt, a);
        against_oracle::<F16>(vals, dense, item, dt, a);
        against_oracle::<i16>(vals, dense, item, dt, a);
        against_oracle::<u16>(vals, dense, item, dt, a);
    }
}

#[test]
fn the_kernel_equals_the_element_oracle_for_every_pair_view_and_thread_count() {
    let f = floats();
    let mut with_nan = f.clone();
    with_nan[N / 3] = f64::NAN;
    for v in [&f, &with_nan] {
        let vals: Vec<Val> = v.iter().map(|&x| Val::D(x)).collect();
        every_target(&vals, &bytes(v), 8, DType::F64);
        let f32s: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let vals: Vec<Val> = f32s.iter().map(|&x| Val::S(x)).collect();
        every_target(&vals, &bytes(&f32s), 4, DType::F32);
    }
    macro_rules! ints {
        ($($t:ty => $d:ident),*) => {$(
            let v: Vec<$t> = f.iter().map(|&x| (x * 1e3) as i64 as $t).collect();
            let vals: Vec<Val> = v.iter().map(|&x| Val::Int(x as i128)).collect();
            every_target(&vals, &bytes(&v), std::mem::size_of::<$t>(), DType::$d);
        )*};
    }
    ints!(i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32, i64 => I64,
          u64 => U64);
}

#[test]
fn float16_and_bool_sources_equal_the_oracle() {
    let h: Vec<F16> = floats()
        .iter()
        .take(50_000)
        .map(|&x| F16::from_f64_numpy(x * 1e-3))
        .collect();
    let vals: Vec<Val> = h.iter().map(|x| Val::S(x.to_f32())).collect();
    every_target(&vals, &bytes(&h), 2, DType::F16);
    let raw: Vec<u8> = (0..50_000u32).map(|i| (i % 3) as u8 * 7).collect();
    let vals: Vec<Val> = raw.iter().map(|&b| Val::Int(i128::from(b != 0))).collect();
    every_target(&vals, &raw, 1, DType::Bool);
}

#[test]
fn a_nan_raises_the_element_path_message_at_any_thread_count() {
    let mut f = floats();
    f[N - 5] = f64::NAN;
    let dense = bytes(&f);
    let view = View::contiguous(&dense, vec![N], 8).unwrap();
    for threads in [1, 4] {
        let mut out = vec![0i16; N];
        let e = cast_threads(&view, DType::F64, false, &mut out, None, threads);
        assert!(matches!(e, Err(Error::Value(m)) if m.starts_with("NaN has no int16")));
    }
}
