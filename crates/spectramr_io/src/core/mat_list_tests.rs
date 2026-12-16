use super::*;
use crate::core::mat::tests::{compressed, elem, file, matrix, write};

/// MATLAB does not pad a `miCOMPRESSED` element, so the next element follows its last byte.
fn unpadded(mut c: Vec<u8>, big: bool) -> Vec<u8> {
    let w: [u8; 4] = c[4..8].try_into().unwrap();
    let n = if big {
        u32::from_be_bytes(w)
    } else {
        u32::from_le_bytes(w)
    } as usize;
    c.truncate(8 + n);
    c
}

fn f64s(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| (i as f64).to_le_bytes()).collect()
}

fn listed(tag: &str, elements: &[Vec<u8>], big: bool) -> Vec<(String, Vec<usize>, String)> {
    let p = write(tag, &file(elements, big));
    list_variables(&p)
        .unwrap()
        .into_iter()
        .map(|v| (v.name, v.shape, v.class))
        .collect()
}

#[test]
fn v5_variables_are_listed_in_file_order_with_scipys_class_names() {
    for big in [false, true] {
        let tag = if big { "be" } else { "le" };
        let d = elem(9, &[1, 2, 3, 4, 5, 6], big);
        let got = listed(
            tag,
            &[
                matrix(6, false, &[2, 3], "x", &[elem(9, &f64s(6), big)], big),
                matrix(9, false, &[2, 3], "u", std::slice::from_ref(&d), big),
                unpadded(
                    compressed(
                        &matrix(12, false, &[1, 1], "z", &[elem(5, &[0; 4], big)], big),
                        big,
                    ),
                    big,
                ),
            ],
            big,
        );
        let names: Vec<_> = got.iter().map(|v| (v.0.as_str(), v.2.as_str())).collect();
        assert_eq!(names, [("x", "double"), ("u", "uint8"), ("z", "int32")]);
        assert_eq!(got[0].1, vec![2, 3]);
    }
}

#[test]
fn an_empty_file_lists_nothing_and_a_foreign_file_raises() {
    assert!(listed("empty", &[], false).is_empty());
    let p = write("foreign", b"not a mat file at all");
    assert!(matches!(list_variables(&p), Err(Error::Value(m)) if m.contains("not a MATLAB")));
}

#[test]
fn a_v70_file_raises_rather_than_listing() {
    let p = write(
        "v70",
        &[b"MATLAB 7.0 MAT-file".as_slice(), &[0; 200]].concat(),
    );
    assert!(list_variables(&p).is_err());
}
