//! Python's `repr` of the values the owner's messages print (numbers, tuples, a two-entry dict
//! through `pprint.pformat`), so a message raised in Rust reads as the Python one did.
//! Peak memory: the message string.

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
        assert_eq!(super::tuple(&[24.0, 20.0, 16.0], true), "(24, 20, 16)");
    }
}
