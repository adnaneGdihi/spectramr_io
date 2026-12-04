//! NRRD core: header fields, refusals, and the affine of the declared frame.

use super::error::Error;
use super::geometry::Frame;
use super::nrrd::header_affine;
use super::nrrd_header::{parse, vectors};

fn head(text: &str) -> Result<super::nrrd_header::Header, Error> {
    parse(&mut std::io::BufReader::new(text.as_bytes()))
}

#[test]
fn vectors_accept_none_and_refuse_garbage() {
    let v = vectors("(0,-0.5,0) (0.7,0,0) none").unwrap();
    assert_eq!(
        v,
        vec![Some(vec![0.0, -0.5, 0.0]), Some(vec![0.7, 0.0, 0.0]), None]
    );
    assert!(vectors("(0,1,x)").is_err());
    assert!(vectors("(0,1,0").is_err());
    assert!(vectors("nonesuch").is_err());
}

#[test]
fn refuses_unread_encodings_and_list_data_files() {
    for enc in ["bzip2", "hex", "ascii"] {
        let t = format!("NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: {enc}\n\n");
        assert!(matches!(head(&t), Err(Error::Unsupported(_))), "{enc}");
    }
    let t = "NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\ndata file: LIST\n\n";
    assert!(matches!(head(t), Err(Error::Unsupported(_))));
}

#[test]
fn repeated_field_and_missing_blank_line_raise() {
    let t = "NRRD0004\ntype: uchar\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\n\n";
    assert!(head(t).is_err());
    assert!(head("NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\n").is_err());
}

#[test]
fn detached_header_may_end_at_eof() {
    let t = "NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\ndata file: v.raw\n";
    let h = head(t).unwrap();
    assert_eq!(
        h.data,
        super::nrrd_header::DataFile::Detached("v.raw".into())
    );
    assert_eq!(h.header_len, t.len() as u64);
}

#[test]
fn a_detached_header_cut_mid_line_is_refused() {
    // Cut from `byte skip: 1024` and from `sizes: 64 64 32`: each still parses as a field.
    let cuts = [
        "NRRD0004\ntype: uchar\ndimension: 1\nsizes: 2\nencoding: raw\ndata file: v.raw\nbyte skip: 10",
        "NRRD0004\ntype: uchar\ndimension: 3\nencoding: raw\ndata file: v.raw\nsizes: 64 64 3",
    ];
    for t in cuts {
        assert!(
            matches!(head(t), Err(Error::Value(m)) if m.contains("ends inside a line")),
            "{t:?}"
        );
        // The same header with its last line ended is a complete detached header.
        assert!(head(&format!("{t}\n")).is_ok(), "{t:?}");
    }
}

#[test]
fn affine_uses_directions_in_the_declared_frame() {
    let t = "NRRD0004\ntype: uchar\ndimension: 3\nspace: left-posterior-superior\nsizes: 6 5 4\n\
             space directions: (0,-0.5,0) (0.7,0,0) (0,0,2)\nspace origin: (10,-20,30)\nencoding: raw\n\n";
    let h = head(t).unwrap();
    assert_eq!(h.space, Some(Frame::Lps));
    let (m, axes) = header_affine(&h).unwrap();
    assert_eq!(axes, vec![0, 1, 2]);
    assert_eq!((m[1][0], m[0][1], m[2][2]), (-0.5, 0.7, 2.0));
    assert_eq!([m[0][3], m[1][3], m[2][3]], [10.0, -20.0, 30.0]);
}

#[test]
fn unknown_space_gives_no_affine_rather_than_a_guess() {
    let t = "NRRD0004\ntype: uchar\ndimension: 3\nspace: scanner-xyz\nsizes: 2 2 2\n\
             space directions: (1,0,0) (0,1,0) (0,0,1)\nencoding: raw\n\n";
    let h = head(t).unwrap();
    assert!(header_affine(&h).is_none());
}
