//! Planted dims whose product wraps in 64 bits. Each dim is a miINT32, so below 2^31.

use super::tests::{elem, file, matrix, read, sel, write};

#[test]
fn struct_dims_whose_product_wraps_to_one_are_refused() {
    // (2^64 - 1)^2 = 1 mod 2^64: a naive product of these eight dims wraps to 1 and passes as 1x1.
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
    assert!(err.to_string().contains("overflows"), "{err}");
}
