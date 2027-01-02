use super::*;

#[test]
fn header_matches_numpy_save() {
    let num = |d, big| descr(d, big).unwrap();
    let h = header(&num(DType::F32, false), false, &[2, 3]).unwrap();
    let want = b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
    assert_eq!(&h[..want.len()], want);
    assert_eq!(h.len() % 64, 0);
    assert_eq!(*h.last().unwrap(), b'\n');
    let s = header(&num(DType::U8, false), false, &[]).unwrap();
    assert!(
        String::from_utf8_lossy(&s)
            .contains("'descr': '|u1', 'fortran_order': False, 'shape': (), }")
    );
    let b = header(&num(DType::Bool, false), false, &[5]).unwrap();
    assert!(
        String::from_utf8_lossy(&b).contains("'|b1'")
            && String::from_utf8_lossy(&b).contains("(5,)")
    );
    assert!(
        String::from_utf8_lossy(&header(&num(DType::C64, true), true, &[2, 3]).unwrap())
            .contains("'>c8', 'fortran_order': True")
    );
}

#[test]
fn bfloat16_is_refused_by_name() {
    let e = descr(DType::BF16, false).unwrap_err().to_string();
    assert!(e.contains("bfloat16"), "{e}");
}

#[test]
fn fortran_input_is_written_as_held() {
    let b: Vec<u8> = (0u8..6).collect();
    let c = View::contiguous(&b, vec![3, 2], 1).unwrap();
    let f = c.reversed();
    let mut out = Vec::new();
    write(&mut out, &f, &Elem::numeric(DType::U8, false).unwrap()).unwrap();
    assert!(String::from_utf8_lossy(&out).contains("'fortran_order': True, 'shape': (2, 3)"));
    assert_eq!(&out[out.len() - 6..], &b[..]);
}
