use super::*;

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers, read only.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn i16_of(src: &[f64]) -> Result<Vec<i16>> {
    let view = View::contiguous(bytes(src), vec![src.len()], 8)?;
    let mut out = vec![0i16; src.len()];
    cast(&view, DType::F64, false, &mut out)?;
    Ok(out)
}

#[test]
fn integers_round_half_to_even_then_saturate() {
    let got = i16_of(&[0.5, 1.5, 2.5, -0.5, -2.5, 4e4, -4e4, f64::INFINITY]);
    assert_eq!(got.unwrap(), [0, 2, 2, 0, -2, 32767, -32768, 32767]);
}

#[test]
fn nan_raises_where_the_python_writer_stores_zero() {
    let e = i16_of(&[1.0, f64::NAN]);
    assert!(matches!(e, Err(Error::Value(m)) if m.starts_with("NaN has no int16")));
}

#[test]
fn a_float_cast_of_a_nan_keeps_it() {
    let src = [f64::NAN];
    let view = View::contiguous(bytes(&src), vec![1], 8).unwrap();
    let mut out = [0f32; 1];
    cast(&view, DType::F64, false, &mut out).unwrap();
    assert!(out[0].is_nan());
}

#[test]
fn a_float16_bound_past_the_range_raises() {
    let h = [F16::from_f32(32768.0), F16::from_f32(100.0)];
    let view = View::contiguous(bytes(&h), vec![2], 2).unwrap();
    let mut out = [0i16; 2];
    let e = cast(&view, DType::F16, false, &mut out);
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("float16")));
}

fn overflow(e: Result<Option<(i128, i128)>>) -> String {
    match e {
        Err(Error::Overflow(m)) => m,
        other => panic!("expected OverflowError, got {other:?}"),
    }
}

/// Owner ruling 2026-12-19: numpy before 2.5 raises NEP 50's OverflowError when a target bound
/// lies outside an integer source's dtype; the writer raises with it and never saturates.
#[test]
fn integer_to_integer_raises_on_a_bound_outside_the_source_dtype() {
    // the low bound outside, met first even when the high bound is outside too
    let cases = [
        (DType::I8, "int16", (-32768, 32767), "-32768", "int8"),
        (DType::U8, "int16", (-32768, 32767), "-32768", "uint8"),
        (DType::U16, "int16", (-32768, 32767), "-32768", "uint16"),
        (DType::U64, "int16", (-32768, 32767), "-32768", "uint64"),
        // the high bound outside, the low one held
        (DType::I8, "uint16", (0, 65535), "65535", "int8"),
        (DType::U8, "uint16", (0, 65535), "65535", "uint8"),
        (DType::I16, "uint16", (0, 65535), "65535", "int16"),
    ];
    for (src, t, b, bound, name) in cases {
        let m = overflow(check(src, t, Some(b)));
        assert_eq!(
            m,
            format!("Python integer {bound} out of bounds for {name}")
        );
    }
    // through the kernel entry point: nothing is cast
    let src = [0u8, 2, 255];
    let view = View::contiguous(&src, vec![3], 1).unwrap();
    let mut out = [7i16; 3];
    let e = cast(&view, DType::U8, false, &mut out);
    assert!(
        matches!(e, Err(Error::Overflow(m)) if m == "Python integer -32768 out of bounds for uint8")
    );
    assert_eq!(out, [7, 7, 7]);
    let src = [-128i8, -1, 127];
    let view = View::contiguous(bytes(&src), vec![3], 1).unwrap();
    let mut out = [0u16; 3];
    let e = cast(&view, DType::I8, false, &mut out);
    assert!(
        matches!(e, Err(Error::Overflow(m)) if m == "Python integer 65535 out of bounds for int8")
    );
}

#[test]
fn a_source_holding_both_bounds_clips_and_bool_and_float16_are_not_refused() {
    assert_eq!(
        check(DType::I32, "int16", Some((-32768, 32767))).unwrap(),
        Some((-32768, 32767))
    );
    assert_eq!(
        check(DType::Bool, "uint16", Some((0, 65535))).unwrap(),
        Some((0, 1))
    );
    assert_eq!(
        check(DType::F16, "int16", Some((-32768, 32767))).unwrap(),
        Some((-32768, 32767))
    );
    let src = [-40_000i32, -3, 40_000];
    let view = View::contiguous(bytes(&src), vec![3], 4).unwrap();
    let mut out = [0i16; 3];
    cast(&view, DType::I32, false, &mut out).unwrap();
    assert_eq!(out, [-32768, -3, 32767]);
    let src = [70000i64, -3];
    let view = View::contiguous(bytes(&src), vec![2], 8).unwrap();
    let mut wide = [0u16; 2];
    cast(&view, DType::I64, false, &mut wide).unwrap();
    assert_eq!(wide, [65535, 0]);
    // a scaled cast reads float64, so an integer source whose dtype misses a bound still clips
    let src = [0u8, 2, 255];
    let view = View::contiguous(&src, vec![3], 1).unwrap();
    let mut out = [0i16; 3];
    cast_threads(&view, DType::U8, false, &mut out, Some((1.0, -100.0)), 1).unwrap();
    assert_eq!(out, [-100, -98, 155]);
}

#[test]
fn a_strided_big_endian_view_is_gathered_in_c_order() {
    let be: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let view = View::new(&be, 0, vec![3, 2], vec![4, 12], 4).unwrap(); // the transpose of (2, 3)
    let mut out = [0f32; 6];
    cast(&view, DType::F32, true, &mut out).unwrap();
    assert_eq!(out, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn float64_to_float16_rounds_once() {
    let x = 1.0 + 2f64.powi(-11) + 2f64.powi(-40); // just above a halfway point f32 drops
    assert_eq!(F16::from_f64_numpy(x).to_f64(), 1.0 + 2f64.powi(-10));
    assert_eq!(F16::from_f64(x).to_f64(), 1.0);
}

#[test]
fn complex_is_refused_with_the_owner_message() {
    let e = check(DType::C64, "int16", None);
    assert!(matches!(e, Err(Error::Value(m)) if m.starts_with("casting a complex array to int16")));
}

#[test]
fn the_add_subtract_rounding_is_half_to_even_on_every_half_in_range() {
    let halves: Vec<f64> = (-140_000..140_000).map(|k| k as f64 * 0.5).collect();
    let got = i16_of(&halves).unwrap();
    for (x, g) in halves.iter().zip(got) {
        assert_eq!(
            g as f64,
            x.round_ties_even().clamp(-32768.0, 32767.0),
            "{x}"
        );
    }
}
