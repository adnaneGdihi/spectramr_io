use super::tests::{attrs, b64, dir, write, zlib};
use super::*;

fn fails(a: &str, data: &str) -> String {
    let d = dir();
    read_gifti(&write(&d, a, data))
        .err()
        .expect("must raise")
        .to_string()
}

#[test]
fn unknown_and_missing_attributes_raise() {
    let ok = attrs(
        "NIFTI_TYPE_FLOAT32",
        "ASCII",
        "LittleEndian",
        "RowMajorOrder",
        &[1],
    );
    assert!(fails(&ok.replace("ASCII", "Hex"), "1").contains("Encoding"));
    assert!(fails(&ok.replace("FLOAT32", "RGB24"), "1").contains("DataType"));
    assert!(fails(&ok.replace("RowMajorOrder", "Diagonal"), "1").contains("ArrayIndexingOrder"));
    assert!(fails(&ok.replace("LittleEndian", "Middle"), "1").contains("Endian"));
    assert!(fails(&ok.replace("Dim0=\"1\"", ""), "1").contains("Dim0"));
    let bin = ok.replace("ASCII", "Base64Binary");
    assert!(fails(&bin.replace(" Endian=\"LittleEndian\"", ""), "AAAAAA==").contains("Endian"));
}

#[test]
fn wrong_amounts_of_data_raise() {
    let ok = attrs(
        "NIFTI_TYPE_FLOAT32",
        "ASCII",
        "LittleEndian",
        "RowMajorOrder",
        &[2],
    );
    assert!(fails(&ok, "1").contains("1 values"));
    assert!(fails(&ok, "1 2 3").contains("3 values"));
    assert!(fails(&ok, "1 x").contains("not a number"));
    let int = attrs(
        "NIFTI_TYPE_UINT8",
        "ASCII",
        "LittleEndian",
        "RowMajorOrder",
        &[1],
    );
    assert!(fails(&int, "256").contains("outside"));
    assert!(fails(&int, "1.0").contains("not an integer"));
    let bin = ok.replace("ASCII", "Base64Binary");
    assert!(fails(&bin, &b64(&[0; 4])).contains("bytes"));
    let gz = ok.replace("ASCII", "GZipBase64Binary");
    assert!(fails(&gz, &b64(&zlib(&[0; 4]))).contains("zlib"));
}

#[test]
fn a_dimension_product_that_overflows_raises() {
    let a = attrs(
        "NIFTI_TYPE_FLOAT32",
        "Base64Binary",
        "LittleEndian",
        "RowMajorOrder",
        &[usize::MAX, 4],
    );
    assert!(fails(&a, "").contains("overflow"));
}

#[test]
fn an_inflation_bomb_is_refused_before_it_is_allocated() {
    let packed = zlib(&[0u8; 64]);
    let huge = packed.len() * 1033 / 4 + 1;
    let a = attrs(
        "NIFTI_TYPE_FLOAT32",
        "GZipBase64Binary",
        "LittleEndian",
        "RowMajorOrder",
        &[huge],
    );
    assert!(fails(&a, &b64(&packed)).contains("cannot inflate"));
}

#[test]
fn external_paths_cannot_leave_the_directory() {
    let d = dir();
    std::fs::write(d.join("secret.bin"), [0u8; 16]).unwrap();
    let inner = d.join("sub");
    std::fs::create_dir_all(&inner).unwrap();
    let a = attrs(
        "NIFTI_TYPE_UINT8",
        "ExternalFileBinary",
        "LittleEndian",
        "RowMajorOrder",
        &[4],
    );
    for name in ["../secret.bin", "/etc/passwd", "", "sub/../secret.bin"] {
        let p = write(&inner, &format!("{a} ExternalFileName=\"{name}\""), "");
        let e = read_gifti(&p).err().expect(name).to_string();
        assert!(e.contains("relative path"), "{name}: {e}");
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(d.join("secret.bin"), inner.join("link.bin")).unwrap();
        let p = write(&inner, &format!("{a} ExternalFileName=\"link.bin\""), "");
        assert!(
            read_gifti(&p)
                .err()
                .unwrap()
                .to_string()
                .contains("outside")
        );
    }
    let p = write(&inner, &format!("{a} ExternalFileName=\"nope.bin\""), "");
    assert!(read_gifti(&p).is_err());
}

#[test]
fn an_external_file_too_short_for_the_dims_raises() {
    let d = dir();
    std::fs::write(d.join("v.bin"), [0u8; 6]).unwrap();
    let a = attrs(
        "NIFTI_TYPE_UINT8",
        "ExternalFileBinary",
        "LittleEndian",
        "RowMajorOrder",
        &[4],
    );
    let p = write(
        &d,
        &format!("{a} ExternalFileName=\"v.bin\" ExternalFileOffset=\"4\""),
        "",
    );
    assert!(
        read_gifti(&p)
            .err()
            .unwrap()
            .to_string()
            .contains("fewer than")
    );
}

#[test]
fn structure_errors_raise() {
    let d = dir();
    let p = d.join("x.gii");
    std::fs::write(&p, "<GIFTI Version=\"1.0\"></GIFTI>").unwrap();
    assert!(
        read_gifti(&p)
            .err()
            .unwrap()
            .to_string()
            .contains("no DataArray")
    );
    std::fs::write(&p, "<GIFTI><DataArray DataType=\"x\"/></GIFTI>").unwrap();
    assert!(read_gifti(&p).err().unwrap().to_string().contains("empty"));
    std::fs::write(&p, "<GIFTI><DataArray DataType=\"x\"></DataArray></GIFTI>").unwrap();
    assert!(
        read_gifti(&p)
            .err()
            .unwrap()
            .to_string()
            .contains("no Data")
    );
    std::fs::write(&p, [0x1f, 0x8b, 8, 0]).unwrap();
    assert!(matches!(read_gifti(&p), Err(Error::Unsupported(_))));
    assert!(read_gifti(&d.join("missing.gii")).is_err());
}

#[test]
fn ascii_column_major_text_is_ambiguous_over_several_lines() {
    let d = dir();
    let a = attrs(
        "NIFTI_TYPE_FLOAT32",
        "ASCII",
        "LittleEndian",
        "ColumnMajorOrder",
        &[3, 2],
    );
    let s = read_gifti(&write(&d, &a, "1 2 3 4 5 6")).unwrap();
    assert!(s.fortran && s.data == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let e = read_gifti(&write(&d, &a, "1 2\n3 4\n5 6")).err().unwrap();
    assert!(matches!(e, Error::Unsupported(_)));
}
