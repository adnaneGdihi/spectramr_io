//! The values inside one JCAMP-DX record of ParaVision: blank-separated words, `<...>` strings,
//! `(...)` structs and `@N*(...)` runs, split without copying.

/// Most values one parameter may hold after its runs are expanded.
const MAX_VALUES: usize = 1 << 22;
/// Deepest nesting of runs within runs.
const MAX_DEPTH: usize = 8;

pub(super) fn clip(t: &str) -> String {
    t.chars().take(40).collect()
}

pub(super) fn unquote(t: &str) -> String {
    match t.strip_prefix('<').and_then(|t| t.strip_suffix('>')) {
        Some(s) => s.replace('\n', ""),
        None => t.to_owned(),
    }
}

/// The top-level fields of `(a, <b, c>, (d, e))`: `a`, `b, c`, `(d, e)`.
pub(super) fn fields(t: &str) -> Option<Vec<String>> {
    let inner = t.strip_prefix('(')?.strip_suffix(')')?;
    let b = inner.as_bytes();
    let (mut out, mut from, mut i, mut depth) = (Vec::new(), 0, 0, 0usize);
    while i < b.len() {
        match b[i] {
            b'<' => i = string_end(b, i)?,
            b'(' => depth += 1,
            b')' => depth = depth.checked_sub(1)?,
            b',' if depth == 0 => {
                out.push(unquote(inner[from..i].trim()));
                from = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(unquote(inner[from..].trim()));
    Some(out)
}

/// Index of the `>` closing the string that opens at `from`. A backslash escapes the next
/// character, unless the string then never closes: an empty comment is written `<\>`.
fn string_end(b: &[u8], from: usize) -> Option<usize> {
    let mut i = from + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 1,
            b'>' => return Some(i),
            b'<' => break,
            _ => {}
        }
        i += 1;
    }
    b[from..].iter().position(|&c| c == b'>').map(|n| from + n)
}

/// Index of the `)` closing the `(` at `from`; parentheses inside strings do not count.
fn paren_end(b: &[u8], from: usize) -> Option<usize> {
    let (mut i, mut depth) = (from, 0usize);
    while i < b.len() {
        match b[i] {
            b'<' => i = string_end(b, i)?,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

pub(super) fn push_values<'a>(
    s: &'a str,
    out: &mut Vec<&'a str>,
    depth: usize,
) -> std::result::Result<(), &'static str> {
    if depth > MAX_DEPTH {
        return Err("nests runs too deeply");
    }
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let end = match b[i] {
            b'<' => string_end(b, i).ok_or("holds a string without its closing >")? + 1,
            b'(' => paren_end(b, i).ok_or("holds a struct without its closing )")? + 1,
            _ => b[i..]
                .iter()
                .position(u8::is_ascii_whitespace)
                .map_or(b.len(), |n| i + n),
        };
        if let Some((count, open)) = run_at(s, i) {
            let close = paren_end(b, open).ok_or("holds a run without its closing )")?;
            let from = out.len();
            push_values(&s[open + 1..close], out, depth + 1)?;
            let n = out.len() - from;
            if n.checked_mul(count).is_none_or(|t| from + t > MAX_VALUES) {
                return Err("expands to too many values");
            }
            if count == 0 {
                out.truncate(from);
            } else if n > 0 {
                for _ in 1..count {
                    out.extend_from_within(from..from + n);
                }
            }
            i = close + 1;
            continue;
        }
        if out.len() >= MAX_VALUES {
            return Err("holds too many values");
        }
        out.push(&s[i..end]);
        i = end;
    }
    Ok(())
}

/// The count and the index of `(` of a run `@N*(` at `i`.
fn run_at(s: &str, i: usize) -> Option<(usize, usize)> {
    let rest = s.get(i..)?.strip_prefix('@')?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    rest[digits..].strip_prefix("*(")?;
    // A count past usize is as refused as one past `MAX_VALUES`.
    let n = rest[..digits].parse().unwrap_or(usize::MAX);
    (digits > 0).then_some((n, i + 1 + digits + 1))
}
