use super::*;

fn nested(depth: usize) -> String {
    format!("{}{}", "[".repeat(depth), "]".repeat(depth))
}

// A stack overflow aborts the process, so a modest stack makes a regression fail here
// rather than pass on the harness's larger one.
fn parse_small_stack(text: String) -> Result<Value> {
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(move || parse(&text))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn u_escape_refuses_what_python_refuses() {
    // CPython 3.12 json.loads: "Invalid \uXXXX escape" for each of these.
    for bad in [
        r#""\u+123""#,
        r#""\u-12a""#,
        r#""\u 123""#,
        r#""\u0_12""#,
        r#""\u12""#,
    ] {
        assert!(parse(bad).is_err(), "{bad} must be refused");
    }
}

#[test]
fn u_escape_accepts_either_case_hex() {
    assert_eq!(parse(r#""é""#).unwrap(), Value::Str("é".into()));
    assert_eq!(parse(r#""é""#).unwrap(), Value::Str("é".into()));
    assert_eq!(parse(r#""😀""#).unwrap(), Value::Str("\u{1F600}".into()));
}

#[test]
fn deep_nesting_is_an_error_not_a_stack_overflow() {
    let err = parse_small_stack("[".repeat(100_000)).unwrap_err();
    assert!(matches!(err, Error::Value(_)), "{err:?}");
}

#[test]
fn nesting_beyond_64_is_refused_and_64_is_read() {
    assert!(parse(&nested(64)).is_ok());
    assert!(parse(&nested(65)).is_err());
    let objects = format!("{}1{}", "{\"k\": ".repeat(65), "}".repeat(65));
    assert!(parse(&objects).is_err());
}
