//! `float.__repr__`, the form Python's `json.dumps` writes a float in: the shortest round-trip
//! digits, positional for `1e-4 <= |x| < 1e16`, else `d.ddde±XX`. Formatted on the stack, since
//! a store writes one per shift component.

use super::error::{Error, Result};
use std::fmt::Write;

/// A fixed stack buffer for one formatted float (`{:e}` of an f64 is at most 24 bytes).
struct Buf {
    b: [u8; 48],
    n: usize,
}

impl Buf {
    fn new() -> Self {
        Buf { b: [0; 48], n: 0 }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.b[..self.n]).expect("formatted ASCII")
    }
}

impl Write for Buf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.n + s.len();
        self.b
            .get_mut(self.n..end)
            .ok_or(std::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.n = end;
        Ok(())
    }
}

/// `float.__repr__` of `x` appended to `out`. Non-finite values are refused: `json.dumps` would
/// write `NaN`, which no strict reader accepts.
pub fn float_repr(x: f64, out: &mut String) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Value(format!("{x} is not a finite float")));
    }
    // `{:e}` is Rust's shortest round-trip form, as `repr`'s digits: `-1.25e-5`, `0e0`.
    let mut sci = Buf::new();
    write!(sci, "{:e}", x.abs()).expect("an f64 fits the buffer");
    let (mant, exp) = sci
        .as_str()
        .split_once('e')
        .expect("{:e} writes an exponent");
    let mut exp: i32 = exp.parse().expect("{:e} writes an integer exponent");
    let mut tie = Buf::new();
    let mut digits = (&mant[..1], mant.get(2..).unwrap_or(""));
    // A tie between two shortest strings needs 15 or more digits: any shorter candidate is
    // farther than half an ulp from `x`, so it would not read back.
    if 1 + digits.1.len() >= 15
        && let Some(e2) = half_even(x.abs(), 1 + digits.1.len(), &mut tie)
    {
        let t = tie.as_str();
        digits = (&t[..1], &t[1..]);
        exp = e2;
    }
    if x.is_sign_negative() {
        out.push('-');
    }
    let n = 1 + digits.1.len();
    let decpt = exp + 1;
    let all = |out: &mut String| {
        out.push_str(digits.0);
        out.push_str(digits.1);
    };
    if decpt <= -4 || decpt > 16 {
        out.push_str(digits.0);
        if !digits.1.is_empty() {
            out.push('.');
            out.push_str(digits.1);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    } else if decpt <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-decpt) as usize));
        all(out);
    } else if decpt as usize >= n {
        all(out);
        out.extend(std::iter::repeat_n('0', decpt as usize - n));
        out.push_str(".0");
    } else {
        let d = decpt as usize - 1;
        out.push_str(digits.0);
        out.push_str(&digits.1[..d]);
        out.push('.');
        out.push_str(&digits.1[d..]);
    }
    Ok(())
}

/// Where two shortest `n`-digit strings lie equally close to `x` (its exact decimal value is the
/// shortest plus one trailing 5), `repr` keeps the even last digit while `{:e}` rounds up. Only a
/// truncation ending in an even digit differs; its digits go to `into` and its exponent is
/// returned, if it reads back as `x`.
fn half_even(x: f64, n: usize, into: &mut Buf) -> Option<i32> {
    // One digit more, correctly rounded: no tie unless it ends in 5 (cheap, so checked first).
    let mut one_more = Buf::new();
    write!(one_more, "{x:.n$e}").ok()?;
    if !one_more.as_str().split_once('e')?.0.ends_with('5') {
        return None;
    }
    // 800 places hold every finite double exactly, so this is the exact value, not a rounding.
    let wide = format!("{x:.800e}");
    let (mant, e2) = wide.split_once('e')?;
    let exact: String = mant.chars().filter(|&c| c != '.').collect();
    let exact = exact.trim_end_matches('0');
    if exact.len() != n + 1 || !exact.ends_with('5') || (exact.as_bytes()[n - 1] - b'0') % 2 == 1 {
        return None;
    }
    let cand = exact[..n].trim_end_matches('0');
    let e2: i32 = e2.parse().ok()?;
    let text = format!("{}.{}e{e2}", &cand[..1], &cand[1..]);
    if text.parse::<f64>().ok()? != x {
        return None;
    }
    into.write_str(cand).ok()?;
    Some(e2)
}
