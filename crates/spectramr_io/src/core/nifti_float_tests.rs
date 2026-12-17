use super::*;

/// The bytes of a float buffer, which `convert` needs aligned for its element type.
fn bytes<T: Copy>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: `v` is plain floats, any bytes of which are valid, borrowed for the same lifetime.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

fn i16s(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn only_none_float32_and_float64_parse() {
    assert_eq!(Want::parse(None).unwrap(), Want::Native);
    assert_eq!(Want::parse(Some("float32")).unwrap(), Want::F32);
    assert_eq!(Want::parse(Some("float64")).unwrap(), Want::F64);
    for bad in ["float16", "f4", "int16", "", "Float32"] {
        assert!(
            matches!(Want::parse(Some(bad)), Err(Error::Value(_))),
            "{bad}"
        );
    }
}

#[test]
fn scaling_skips_identities_so_zero_keeps_its_sign() {
    let src = i16s(&[0, 3]);
    let mut out = [0f64; 2];
    // slope -2, inter 0: nibabel never adds, so 0 * -2 stays -0.0.
    convert(
        DType::I16,
        &src,
        false,
        Some((-2.0, 0.0)),
        Want::F64,
        2,
        bytes(&mut out),
    )
    .unwrap();
    assert_eq!((out[0].to_bits(), out[1]), ((-0.0f64).to_bits(), -6.0));
    // slope 1, inter 0.5: only the add.
    convert(
        DType::I16,
        &src,
        false,
        Some((1.0, 0.5)),
        Want::F64,
        2,
        bytes(&mut out),
    )
    .unwrap();
    assert_eq!(out, [0.5, 3.5]);
}

#[test]
fn unscaled_values_cast_directly_and_swap() {
    // 2^24 + 1 is not a float32; the cast rounds once, to even.
    let v = (1i32 << 24) + 1;
    let mut out = [0f32; 1];
    convert(
        DType::I32,
        &v.to_be_bytes(),
        true,
        None,
        Want::F32,
        1,
        bytes(&mut out),
    )
    .unwrap();
    assert_eq!(out[0], 16_777_216.0);
    let mut out = [0f64; 1];
    convert(
        DType::I32,
        &v.to_le_bytes(),
        false,
        None,
        Want::F64,
        1,
        bytes(&mut out),
    )
    .unwrap();
    assert_eq!(out[0], f64::from(v));
}

#[test]
fn output_dtype_follows_the_request_then_the_header() {
    use DType::*;
    assert_eq!(Want::Native.output(I16, false), I16);
    assert_eq!(Want::Native.output(I16, true), F32);
    assert_eq!(Want::Native.output(C64, true), C128);
    assert_eq!(Want::F64.output(U8, false), F64);
    assert_eq!(Want::F32.output(F64, true), F32);
}
