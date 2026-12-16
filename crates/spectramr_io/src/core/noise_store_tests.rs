use super::*;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "spectramr_noise_store_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn header() -> Header {
    Header {
        fit_slices: 2,
        support_policy: "band".into(),
    }
}

fn entry(file: &str, v: [(f32, f32); 4]) -> Entry {
    Entry {
        file: file.into(),
        c: 2,
        sigma: v.iter().map(|&(r, i)| Complex::new(r, i)).collect(),
    }
}

fn two() -> Groups {
    let mut g = Groups::new();
    g.insert(
        "2022061001_T1".into(),
        entry(
            "2022061001_T101.h5",
            [
                (1.5, 0.0),
                (0.25, -0.125),
                (0.25, 0.125),
                (2.000_000_1, 0.0),
            ],
        ),
    );
    g.insert(
        "a_b".into(),
        entry(
            "a_b01.h5",
            [(1e-5, 0.0), (0.0, 3.3e-8), (0.0, 0.0), (100_000.5, 0.0)],
        ),
    );
    g
}

/// `json.dumps` of the Python owner's `write_covariances` for `two()` (recorded 2026-12-12).
const PYTHON_BYTES: &str = "{\"format\": 1, \"fit_slices\": 2, \"support_policy\": \"band\", \"calibration\": {\"acs_size\": 24, \"eigen_threshold\": 0.95, \"kernel_size\": 6}, \"groups\": {\"2022061001_T1\": {\"file\": \"2022061001_T101.h5\", \"re\": [[1.5, 0.25], [0.25, 2.0]], \"im\": [[0.0, -0.125], [0.125, 0.0]]}, \"a_b\": {\"file\": \"a_b01.h5\", \"re\": [[9.999999747378752e-06, 0.0], [0.0, 100000.5]], \"im\": [[0.0, 3.2999999177718564e-08], [0.0, 0.0]]}}}";

#[test]
fn the_bytes_are_the_python_owners() {
    assert_eq!(render(&header(), &two()).unwrap(), PYTHON_BYTES);
}

#[test]
fn a_written_store_reads_back_bitwise() {
    let d = scratch("roundtrip");
    let p = write(&d, &header(), two()).unwrap();
    assert_eq!(fs::read_to_string(p).unwrap(), PYTHON_BYTES);
    assert_eq!(read(&d, &header()).unwrap(), two());
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_second_write_merges_and_replaces_a_repeated_group() {
    let d = scratch("merge");
    write(&d, &header(), two()).unwrap();
    let mut more = Groups::new();
    more.insert(
        "c_d".into(),
        entry("c_d01.h5", [(3.0, 0.0), (0.0, 0.0), (0.0, 0.0), (3.0, 0.0)]),
    );
    more.insert(
        "a_b".into(),
        entry("a_b02.h5", [(9.0, 0.0), (0.0, 0.0), (0.0, 0.0), (9.0, 0.0)]),
    );
    write(&d, &header(), more).unwrap();
    let got = read(&d, &header()).unwrap();
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        ["2022061001_T1", "a_b", "c_d"]
    );
    assert_eq!(got["a_b"].file, "a_b02.h5");
    assert_eq!(got["2022061001_T1"], two()["2022061001_T1"]);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_store_fitted_with_other_settings_is_refused() {
    let d = scratch("header");
    write(&d, &header(), two()).unwrap();
    for other in [
        Header {
            fit_slices: 8,
            ..header()
        },
        Header {
            support_policy: "acs".into(),
            ..header()
        },
    ] {
        let e = read(&d, &other).unwrap_err().to_string();
        assert!(e.contains("other settings"), "{e}");
        // a writer refuses to merge into it too, and leaves the file as it was
        assert!(write(&d, &other, two()).is_err());
    }
    assert_eq!(fs::read_to_string(d.join(FILENAME)).unwrap(), PYTHON_BYTES);
    let text = PYTHON_BYTES.replace("\"kernel_size\": 6", "\"kernel_size\": 7");
    let e = parse_store(&text, &header(), Path::new("x.json")).unwrap_err();
    assert!(e.to_string().contains("other settings"), "{e}");
    let StoreError::Mismatch(m) = e else {
        panic!("a settings mismatch is its own variant")
    };
    assert_eq!(m.stored.kernel_size, Some(7.0));
    assert_eq!(m.requested.kernel_size, Some(6.0));
    assert_eq!(m.stored.fit_slices, m.requested.fit_slices);
    // anything else stays an ordinary error
    let e = parse_store("[1]", &header(), Path::new("x.json")).unwrap_err();
    assert!(matches!(e, StoreError::Other(Error::Value(_))), "{e}");
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_group_no_reader_could_use_is_refused_before_anything_is_written() {
    let d = scratch("bad");
    let mut g = two();
    g.get_mut("a_b").unwrap().sigma[0] = Complex::new(f32::NAN, 0.0);
    assert!(
        write(&d, &header(), g)
            .unwrap_err()
            .to_string()
            .contains("not finite")
    );
    let mut g = two();
    g.get_mut("a_b").unwrap().sigma.pop();
    assert!(write(&d, &header(), g).is_err());
    assert!(!d.join(FILENAME).exists());
    let _ = fs::remove_dir_all(&d);
}
