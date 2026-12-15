use super::canonical_json::{MAX_DEPTH, Value, parse, python_repr};

fn refused(bytes: &[u8]) -> &'static str {
    match parse(bytes) {
        Ok(v) => panic!("accepted {:?} as {v:?}", String::from_utf8_lossy(bytes)),
        Err(e) => e.what,
    }
}

#[test]
fn python_float_reprs_round_trip() {
    // Each string is Python's repr of the value (checked with CPython 3.12).
    let cases: &[(f64, &str)] = &[
        (1e16, "1e+16"),
        (9999999999999998.0, "9999999999999998.0"),
        (0.0001, "0.0001"),
        (1e-5, "1e-05"),
        (-0.0, "-0.0"),
        (0.0, "0.0"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (1e22, "1e+22"),
        (0.1 + 0.2, "0.30000000000000004"),
        (100.0, "100.0"),
        (1.5e-7, "1.5e-07"),
        (123.456, "123.456"),
    ];
    for &(v, text) in cases {
        assert_eq!(python_repr(v), text);
        assert_eq!(parse(text.as_bytes()), Ok(Value::Float(v)), "{text}");
    }
}

#[test]
#[allow(clippy::excessive_precision)] // exact binary ties are the point
fn accepts_python_written_exact_tie_floats() {
    // Python 3.12 repr keeps the even digit at an exact tie (CPython: repr(83823317418145.625)).
    for (v, text) in [
        (83823317418145.625, "83823317418145.62"),
        (-134148934775478.125, "-134148934775478.12"),
        (1527095539390664.25, "1527095539390664.2"),
    ] {
        assert_eq!(python_repr(v), text);
        assert_eq!(parse(text.as_bytes()), Ok(Value::Float(v)), "{text}");
    }
}

#[test]
fn accepts_the_canonical_text() {
    let text = br#"{"a":[1,-2,0.5,null,true,false],"b":{"":"x\"y\\\n\u00e9\ud83d\ude00\u007f"},"c":123456789012345678901234567890}"#;
    let v = parse(text).unwrap();
    assert_eq!(
        v.get("c"),
        Some(&Value::Int("123456789012345678901234567890"))
    );
    let s = v.get("b").and_then(|b| b.get("")).and_then(Value::as_str);
    assert_eq!(s, Some("x\"y\\\n\u{e9}\u{1f600}\u{7f}"));
}

#[test]
fn keys_sort_by_code_point() {
    assert!(parse(br#"{"z":1,"\u00e9":2,"\uffff":3,"\ud83d\ude00":4}"#).is_ok());
    assert_eq!(refused(br#"{"\u00e9":1,"z":2}"#), "keys are not sorted");
}

#[test]
fn corrupt_inputs_are_named() {
    let cases: &[(&[u8], &str)] = &[
        (b"", "empty input"),
        (br#"{"a":1"#, "truncated input"),
        (br#"{"a":"x"#, "truncated string"),
        (br#"["\u00e"#, "truncated \\u escape"),
        (b"[\"\xc3\xa9\"]", "non-ASCII byte"),
        (b"[\"\xff\"]", "non-ASCII byte"),
        (b"[\"\x01\"]", "unescaped control character"),
        (br#"{"a":1,"a":2}"#, "duplicate key"),
        (br#"{"b":1,"a":2}"#, "keys are not sorted"),
        (br#"{"a":1} "#, "trailing bytes after the value"),
        (br#"{"a":1}{}"#, "trailing bytes after the value"),
        (br#"{"a": 1}"#, "whitespace is not canonical"),
        (br#"{"a":1, "b":2}"#, "expected a string key"),
        (br#"["\/"]"#, "not a canonical escape"),
        (
            br#"["\u00E9"]"#,
            "a \\u escape takes four lowercase hex digits",
        ),
        (
            br#"["\u0041"]"#,
            "this character has a shorter canonical form",
        ),
        (
            br#"["\u000a"]"#,
            "this character has a shorter canonical form",
        ),
        (br#"["\ud800"]"#, "lone surrogate"),
        (br#"["\ude00"]"#, "lone surrogate"),
        (br#"["\ud800\u0041"]"#, "lone surrogate"),
        (b"[01]", "not a canonical integer"),
        (b"[-0]", "not a canonical integer"),
        (b"[1.50]", "float is not Python's shortest repr"),
        (b"[1e16]", "float is not Python's shortest repr"),
        (b"[1E+16]", "float is not Python's shortest repr"),
        (b"[1.0e+16]", "float is not Python's shortest repr"),
        (b"[1e+400]", "float out of range"),
        (b"[NaN]", "not a JSON value"),
        (b"[Infinity]", "not a JSON value"),
        (b"[nul]", "not a JSON value"),
        (b"[1.2.3]", "not a canonical float"),
        (b"[1,]", "not a JSON value"),
        (b"[1:2]", "expected ',' or ']'"),
        (br#"{1:2}"#, "expected a string key"),
        (br#"{"a"1}"#, "expected ':' after a key"),
    ];
    for (bytes, what) in cases {
        assert_eq!(
            refused(bytes),
            *what,
            "{:?}",
            String::from_utf8_lossy(bytes)
        );
    }
}

#[test]
fn huge_numbers_and_deep_nesting_are_bounded() {
    let long = format!("[{}]", "9".repeat(65));
    assert_eq!(
        refused(long.as_bytes()),
        "integer longer than MAX_INT_DIGITS"
    );
    let float = format!("[1.{}]", "1".repeat(400));
    assert_eq!(refused(float.as_bytes()), "not a canonical float");
    let ok = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
    assert!(parse(ok.as_bytes()).is_ok());
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert_eq!(refused(deep.as_bytes()), "nesting deeper than MAX_DEPTH");
}

#[test]
fn every_truncation_of_a_valid_text_is_refused() {
    let text = br#"{"a":[1,-2.5,"\u00e9x",{"b":null}],"c":true}"#;
    assert!(parse(text).is_ok());
    for n in 0..text.len() {
        assert!(parse(&text[..n]).is_err(), "prefix {n}");
    }
}
