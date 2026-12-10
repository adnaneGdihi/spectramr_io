use super::*;

const H: Header = Header {
    slices: 4,
    upsample: 50,
};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "spectramr_shift_store_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn groups(items: &[(&str, &[(f64, f64)])]) -> Groups {
    items
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_vec()))
        .collect()
}

fn repr(x: f64) -> String {
    let mut s = String::new();
    super::super::py_float::float_repr(x, &mut s).unwrap();
    s
}

#[test]
// The tie cases are written as their exact binary values, which have more digits than repr's.
#[allow(clippy::excessive_precision)]
fn floats_are_written_as_python_repr_writes_them() {
    let cases = [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (0.5, "0.5"),
        (-0.25, "-0.25"),
        (0.1, "0.1"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (1e15, "1000000000000000.0"),
        (9999999999999998.0, "9999999999999998.0"),
        (1e16, "1e+16"),
        (1.2345678901234568e17, "1.2345678901234568e+17"),
        (1e100, "1e+100"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (123.456, "123.456"),
        (0.30000000000000004, "0.30000000000000004"),
        // exact ties between two shortest strings: repr keeps the even digit
        (83823317418145.625, "83823317418145.62"),
        (-134148934775478.125, "-134148934775478.12"),
        (1527095539390664.25, "1527095539390664.2"),
        (-12.34, "-12.34"),
    ];
    for (x, want) in cases {
        assert_eq!(repr(x), want, "{x:e}");
    }
}

#[test]
fn the_file_is_the_bytes_json_dumps_writes() {
    // json.dumps({"format": 1, "registration_slices": 4, "upsample": 50, "groups": {...}}),
    // keys sorted, one key needing escapes (ensure_ascii, lower-case hex, a surrogate pair).
    let g = groups(&[
        ("b|c", &[(0.0, 0.0), (0.5, -0.25)]),
        ("a\"é\u{1F600}\n", &[(1e-05, 2.0)]),
    ]);
    let want = "{\"format\": 1, \"registration_slices\": 4, \"upsample\": 50, \"groups\": \
                {\"a\\\"\\u00e9\\ud83d\\ude00\\n\": [[1e-05, 2.0]], \"b|c\": [[0.0, 0.0], [0.5, -0.25]]}}";
    assert_eq!(render(H, &g).unwrap(), want);
    assert_eq!(
        render(H, &Groups::new()).unwrap(),
        "{\"format\": 1, \"registration_slices\": 4, \"upsample\": 50, \"groups\": {}}"
    );
}

#[test]
fn what_is_written_is_what_is_read_and_a_second_writer_merges() {
    let d = scratch("merge");
    assert!(read(&d, H).unwrap().is_empty());
    write(&d, H, groups(&[("g1", &[(1.0, 2.0)])])).unwrap();
    write(
        &d,
        H,
        groups(&[("g2", &[(3.0, 4.0)]), ("g1", &[(1.0, 2.0)])]),
    )
    .unwrap();
    assert_eq!(
        read(&d, H).unwrap(),
        groups(&[("g1", &[(1.0, 2.0)]), ("g2", &[(3.0, 4.0)])])
    );
    assert!(d.join("nex_shifts.json.lock").is_file());
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_stored_group_is_not_silently_overwritten() {
    let d = scratch("overwrite");
    write(&d, H, groups(&[("g", &[(0.0, 0.0), (0.5, 0.5)])])).unwrap();
    let before = fs::read(d.join(FILENAME)).unwrap();
    let e = write(&d, H, groups(&[("g", &[(0.0, 0.0), (0.5, 0.52)])])).unwrap_err();
    assert!(e.to_string().contains("already holds other shifts"), "{e}");
    let e = write(&d, H, groups(&[("g", &[(0.0, -0.0), (0.5, 0.5)])])).unwrap_err();
    assert!(e.to_string().contains("already holds other shifts"), "{e}");
    assert_eq!(fs::read(d.join(FILENAME)).unwrap(), before);
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_store_made_with_other_settings_is_refused_on_read_and_on_write() {
    let d = scratch("header");
    write(&d, H, groups(&[("g", &[(0.0, 1.0)])])).unwrap();
    for other in [
        Header {
            slices: 5,
            upsample: 50,
        },
        Header {
            slices: 4,
            upsample: 51,
        },
    ] {
        let e = read(&d, other).unwrap_err().to_string();
        assert!(
            e.contains("was written with") && e.contains("'registration_slices': 4"),
            "{e}"
        );
        assert!(write(&d, other, groups(&[("h", &[(0.0, 1.0)])])).is_err());
    }
    fs::write(
        d.join(FILENAME),
        b"{\"registration_slices\": 4, \"upsample\": 50, \"groups\": {}}",
    )
    .unwrap();
    assert!(
        read(&d, H)
            .unwrap_err()
            .to_string()
            .contains("'format': None")
    );
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn groups_no_reader_could_use_are_refused_before_anything_is_written() {
    let d = scratch("bad");
    for bad in [
        groups(&[("g", &[])]),
        groups(&[("", &[(0.0, 0.0)])]),
        groups(&[("g", &[(f64::NAN, 0.0)])]),
    ] {
        assert!(write(&d, H, bad).is_err());
    }
    assert!(!d.join(FILENAME).exists());
    let _ = fs::remove_dir_all(d);
}

#[test]
fn the_parser_reads_what_json_loads_reads_and_refuses_what_it_refuses() {
    let p = Path::new("x");
    let g = parse_store(
        "{\"format\":1,\"registration_slices\":4.0,\"upsample\":50,\"groups\":{\"k\\u00e9\":[[0,-1.5E+2]],\"k\\u00e9\":[[1,2]]}}",
        H,
        p,
    )
    .unwrap();
    assert_eq!(g, groups(&[("k\u{e9}", &[(1.0, 2.0)])]));
    for bad in [
        "{\"format\": 1} x",
        "[1.]",
        "{\"a\": \"\u{1}\"}",
        "{\"a\": 01}",
        "{\"a\": \"\\ud800\"}",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    let rows =
        "{\"format\":1,\"registration_slices\":4,\"upsample\":50,\"groups\":{\"k\":[[1,2,3]]}}";
    assert!(
        parse_store(rows, H, p)
            .unwrap_err()
            .to_string()
            .contains("[dy, dx] pair")
    );
}
