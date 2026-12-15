//! Python's `repr` of the values the owner's messages print (numbers, tuples, a two-entry dict
//! through `pprint.pformat`), so a message raised in Rust reads as the Python one did.
//! Peak memory: the message string.

use super::subject::{Entry, Meta};

/// `repr(float(v))`: the shortest round-trip digits, positional for exponents -4 <= e < 16.
pub fn float(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sci = format!("{v:e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let point = exp + 1;
        let s = if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            let (a, b) = digits.split_at(point as usize);
            format!("{a}.{b}")
        };
        return format!("{sign}{s}");
    }
    let m = if digits.len() > 1 {
        format!("{}.{}", &digits[..1], &digits[1..])
    } else {
        digits
    };
    let es = if exp < 0 { '-' } else { '+' };
    format!("{sign}{m}e{es}{:02}", exp.abs())
}

/// `format(v, f".{p}g")` (`:g` is `p = 6`): `p` significant digits, trailing zeros dropped,
/// exponent form outside `-4 <= e < p`.
pub fn general(v: f64, p: usize) -> String {
    if !v.is_finite() {
        return float(v);
    }
    let p = p.max(1);
    let sci = format!("{v:.*e}", p - 1);
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if (-4..p as i32).contains(&exp) {
        return trim(format!("{v:.*}", (p as i32 - 1 - exp).max(0) as usize));
    }
    let es = if exp < 0 { '-' } else { '+' };
    format!("{}e{es}{:02}", trim(mant.to_string()), exp.abs())
}

/// `repr(tuple(v))` of ints (`ints`) or floats.
pub fn tuple(v: &[f64], ints: bool) -> String {
    let items: Vec<String> = v
        .iter()
        .map(|&x| {
            if ints {
                format!("{}", x as i64)
            } else {
                float(x)
            }
        })
        .collect();
    match items.len() {
        1 => format!("({},)", items[0]),
        _ => format!("({})", items.join(", ")),
    }
}

/// `repr(s)` of a name without quotes or backslashes in it.
pub fn string(s: &str) -> String {
    format!("'{s}'")
}

/// `repr(list)` of names without quotes or backslashes in them.
pub fn list<S: AsRef<str>>(items: &[S]) -> String {
    let quoted: Vec<String> = items.iter().map(|s| string(s.as_ref())).collect();
    format!("[{}]", quoted.join(", "))
}

/// `pprint.pformat({a: x, b: y})` of two short entries: keys sorted, one line up to 80 columns.
pub fn pair_dict<'s>(a: &'s str, x: &'s str, b: &'s str, y: &'s str) -> String {
    let ((a, x), (b, y)) = if b < a {
        ((b, y), (a, x))
    } else {
        ((a, x), (b, y))
    };
    let one = format!("{{{}: {x}, {}: {y}}}", string(a), string(b));
    if one.len() <= 80 {
        return one;
    }
    format!("{{{}: {x},\n {}: {y}}}", string(a), string(b))
}

/// `repr(tuple(shape))`.
pub use super::super::core::shape::repr as shape;

/// Python's `str(value)` of a scalar entry (`None`, a string, an int, a float, a bool); `None`
/// for any other entry, whose text each caller words itself.
pub fn scalar_str(e: &Entry<'_>) -> Option<String> {
    Some(match e {
        Entry::Meta(Meta::None) => "None".into(),
        Entry::Meta(Meta::Str(v)) => v.clone(),
        Entry::Meta(Meta::Int(v)) => v.to_string(),
        Entry::Meta(Meta::Float(v)) => float(*v),
        Entry::Meta(Meta::Bool(v)) => (if *v { "True" } else { "False" }).into(),
        _ => return None,
    })
}

/// Python's `repr(value)` of a scalar metadata value; `None` for any other value.
pub fn scalar_repr(m: &Meta) -> Option<String> {
    match m {
        Meta::Str(v) => Some(string(v)),
        m => scalar_str(&Entry::Meta(m.clone())),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn floats_print_as_python_does() {
        for (v, s) in [
            (1.0, "1.0"),
            (1.2, "1.2"),
            (0.1 + 0.2, "0.30000000000000004"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1e16, "1e+16"),
            (123456.0, "123456.0"),
            (-2.5e-7, "-2.5e-07"),
        ] {
            assert_eq!(super::float(v), s);
        }
        // CPython 3.12 `python3 -I -c 'print(repr(x))'`: ties keep the even digit, the rest as before.
        for (v, s) in [
            (83823317418145.625, "83823317418145.62"),
            (-0.0, "-0.0"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(super::float(v), s);
        }
        assert_eq!(super::tuple(&[24.0, 20.0, 16.0], true), "(24, 20, 16)");
        for (v, p, s) in [
            (2.0, 6, "2"),
            (2.5, 6, "2.5"),
            (1e-5, 6, "1e-05"),
            (1234567.0, 6, "1.23457e+06"),
            (1.23456, 3, "1.23"),
            (99.96, 3, "100"),
            (1000.0, 3, "1e+03"),
            (0.000123456, 3, "0.000123"),
            (-0.0, 6, "-0"),
        ] {
            assert_eq!(super::general(v, p), s);
        }
    }
}
