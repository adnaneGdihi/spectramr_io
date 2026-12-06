use super::*;

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers, read only.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn i16_of(src: &[f64], nan: NanRule) -> Result<Vec<i16>> {
    let view = View::contiguous(bytes(src), vec![src.len()], 8)?;
    let mut out = vec![0i16; src.len()];
    cast(&view, DType::F64, false, nan, Out::I16(&mut out))?;
    Ok(out)
}

#[test]
fn integers_round_half_to_even_then_saturate() {
    let got = i16_of(
        &[0.5, 1.5, 2.5, -0.5, -2.5, 4e4, -4e4, f64::INFINITY],
        NanRule::Raise,
    );
    assert_eq!(got.unwrap(), [0, 2, 2, 0, -2, 32767, -32768, 32767]);
}

#[test]
fn nan_raises_by_default_and_is_zero_only_when_asked() {
    assert!(
        matches!(i16_of(&[f64::NAN], NanRule::Raise), Err(Error::Value(m)) if m.contains("nan='zero'"))
    );
    assert_eq!(i16_of(&[1.0, f64::NAN], NanRule::Zero).unwrap(), [1, 0]);
}

#[test]
fn a_float16_bound_past_the_range_raises() {
    let h = [F16::from_f32(32768.0), F16::from_f32(100.0)];
    let view = View::contiguous(bytes(&h), vec![2], 2).unwrap();
    let mut out = [0i16; 2];
    let e = cast(&view, DType::F16, false, NanRule::Zero, Out::I16(&mut out));
    assert!(matches!(e, Err(Error::Value(m)) if m.contains("float16")));
}

#[test]
fn integer_sources_that_cannot_hold_a_bound_overflow_as_nep50() {
    let src = [1u8, 2];
    let view = View::contiguous(&src, vec![2], 1).unwrap();
    let mut out = [0i16; 2];
    let e = cast(&view, DType::U8, false, NanRule::Raise, Out::I16(&mut out));
    assert!(
        matches!(e, Err(Error::Overflow(m)) if m == "Python integer -32768 out of bounds for uint8")
    );
    let mut wide = [0u16; 2];
    let src = [70000i64, -3];
    let view = View::contiguous(bytes(&src), vec![2], 8).unwrap();
    cast(
        &view,
        DType::I64,
        false,
        NanRule::Raise,
        Out::U16(&mut wide),
    )
    .unwrap();
    assert_eq!(wide, [65535, 0]);
}

#[test]
fn a_strided_big_endian_view_is_gathered_in_c_order() {
    let be: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let view = View::new(&be, 0, vec![3, 2], vec![4, 12], 4).unwrap(); // the transpose of (2, 3)
    let mut out = [0f32; 6];
    cast(&view, DType::F32, true, NanRule::Raise, Out::F32(&mut out)).unwrap();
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
    let got = i16_of(&halves, NanRule::Raise).unwrap();
    for (x, g) in halves.iter().zip(got) {
        assert_eq!(
            g as f64,
            x.round_ties_even().clamp(-32768.0, 32767.0),
            "{x}"
        );
    }
}
