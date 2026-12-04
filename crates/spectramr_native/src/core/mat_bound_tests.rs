//! Planted dims whose product wraps in 64 bits. Each dim is a miINT32, so below 2^31.

use super::tests::{elem, file, matrix, read, sel, write};

#[test]
fn struct_dims_whose_product_wraps_to_one_are_refused() {
    // (2^64 - 1)^2 = 1 mod 2^64: a naive product of these eight dims wraps to 1 and passes as 1x1;
    // descend() checks each dim against 1, so the struct is an array and refused as one.
    let dims = [65535, 65537, 65535, 65537, 641, 6700417, 641, 6700417];
    let field = matrix(
        6,
        false,
        &[1, 1],
        "",
        &[elem(9, &1f64.to_le_bytes(), false)],
        false,
    );
    let content = [
        elem(5, &4u32.to_le_bytes(), false),
        elem(1, b"x\0\0\0", false),
        field,
    ];
    let s = matrix(2, false, &dims, "s", &[content.concat()], false);
    let p = write("struct_wrap", &file(&[s], false));
    let err = read(&p, &sel("s/x", vec![])).err().unwrap();
    assert!(err.to_string().contains("MAT struct array"), "{err}");
}

#[test]
fn a_header_field_over_16_mib_is_refused_before_allocation() {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;
    // A compressed matrix whose dims element declares 17 MiB; the stream holds only the tags.
    let n_dims: u32 = 17 << 20;
    let mut inner = Vec::new();
    inner.extend_from_slice(&14u32.to_le_bytes());
    inner.extend_from_slice(&(n_dims + 64).to_le_bytes());
    inner.extend(elem(6, &[6, 0, 0, 0, 0, 0, 0, 0], false));
    inner.extend_from_slice(&5u32.to_le_bytes());
    inner.extend_from_slice(&n_dims.to_le_bytes());
    let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
    z.write_all(&inner).unwrap();
    let mut body = z.finish().unwrap();
    // Trailing bytes after the zlib stream lift the 1032:1 bound above the declared size.
    body.resize(body.len() + (n_dims as usize / 1000), 0);
    let p = write("hdr_cap", &file(&[elem(15, &body, false)], false));
    let err = read(&p, &sel("x", vec![])).err().unwrap();
    assert!(err.to_string().contains("MAT header field"), "{err}");
}
