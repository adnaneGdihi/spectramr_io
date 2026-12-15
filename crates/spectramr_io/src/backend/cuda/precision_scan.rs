//! The reader of the device-parity case tables in `tests/*.py`, for the precision gate
//! (`precision_tests`). It reads the literal tables only: a `CASES = [...]` list named in a
//! `@pytest.mark.parametrize(<names>, CASES)` header, and `_heads_cases.py`'s `BITWISE`,
//! `TOLERANCE` and `ATOL`. Anything it cannot read is an `Err` that names the text, never a skip.

use super::precision_tests::Class;
use std::collections::HashMap;

/// How a table's tolerance column reads.
#[derive(Clone, Copy)]
pub(super) struct Spec {
    pub file: &'static str,
    /// Its rows name `degrade:<source>/<axis>` (else `stage:<name>`).
    pub degrade: bool,
    /// A tolerance of 0.0 runs `assert_bitwise` (else `err <= 0 * peak`: equal values).
    pub zero_bitwise: bool,
    /// The `_device_parity.py` constant a `"ulp"` tolerance stands for.
    pub ulp: Option<&'static str>,
}

/// `src` with every `#` comment removed (strings kept, so a `#` inside one survives).
pub(super) fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let (mut quote, mut esc, mut comment) = (None::<char>, false, false);
    for c in src.chars() {
        if comment {
            if c == '\n' {
                comment = false;
                out.push(c);
            }
            continue;
        }
        match quote {
            Some(q) => {
                if c == q && !esc {
                    quote = None;
                }
                esc = !esc && c == '\\';
            }
            None if c == '#' => {
                comment = true;
                continue;
            }
            None if c == '"' || c == '\'' => quote = Some(c),
            None => {}
        }
        out.push(c);
    }
    out
}

/// The text inside the bracket that opens at byte `at` of comment-free `s`, to its match.
fn enclosed(s: &str, at: usize) -> Option<&str> {
    let (mut depth, mut quote) = (0i32, None::<char>);
    let mut prev = ' ';
    for (i, c) in s[at..].char_indices() {
        match quote {
            Some(q) if c == q && prev != '\\' => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if "([{".contains(c) => depth += 1,
            None if ")]}".contains(c) => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[at + 1..at + i]);
                }
            }
            None => {}
        }
        prev = c;
    }
    None
}

/// `s` split at each `sep` outside brackets and strings; a trailing empty piece is dropped.
pub(super) fn split_top(s: &str, sep: char) -> Vec<&str> {
    let (mut out, mut depth, mut quote, mut start) = (Vec::new(), 0i32, None::<char>, 0);
    let mut prev = ' ';
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) if c == q && prev != '\\' => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if "([{".contains(c) => depth += 1,
            None if ")]}".contains(c) => depth -= 1,
            None if c == sep && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            None => {}
        }
        prev = c;
    }
    out.push(s[start..].trim());
    if out.last().is_some_and(|p| p.is_empty()) {
        out.pop();
    }
    out
}

/// The inside of the bracket opened by the column-0 assignment `name = <bracket>`.
pub(super) fn assigned<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let head = format!("{name} = ");
    let mut off = 0;
    for line in src.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix(&head) {
            let at = off + head.len() + (rest.len() - rest.trim_start().len());
            return enclosed(src, at);
        }
        off += line.len();
    }
    None
}

/// The column-0 constants `A, B = "x", 2` of `src`, by name, as their literal text.
pub(super) fn constants(src: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in src.lines() {
        let Some((lhs, rhs)) = line.split_once(" = ") else {
            continue;
        };
        let upper = |n: &&str| {
            n.chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        };
        let names: Vec<&str> = lhs.split(',').map(str::trim).collect();
        let vals = split_top(rhs, ',');
        if !lhs.starts_with(' ')
            && names.iter().all(|n| !n.is_empty() && upper(n))
            && names.len() == vals.len()
        {
            out.extend(
                names
                    .iter()
                    .zip(vals)
                    .map(|(n, v)| (n.to_string(), v.to_string())),
            );
        }
    }
    out
}

pub(super) fn unquote(s: &str) -> Option<&str> {
    let s = s.trim();
    let q = s.chars().next().filter(|q| *q == '"' || *q == '\'')?;
    s.strip_prefix(q)?.strip_suffix(q)
}

/// The column names of the first `@pytest.mark.parametrize(<names>, CASES ...)` in `src`.
fn columns(src: &str) -> Option<Vec<String>> {
    let tag = "@pytest.mark.parametrize(";
    src.match_indices(tag).find_map(|(i, _)| {
        let args = split_top(enclosed(src, i + tag.len() - 1)?, ',');
        if args.get(1) != Some(&"CASES") {
            return None;
        }
        let head = args[0];
        let names: Vec<&str> = match head.strip_prefix('(') {
            Some(t) => split_top(t.strip_suffix(')')?, ','),
            None => unquote(head)?.split(',').collect(),
        };
        names
            .iter()
            .map(|n| unquote(n).or(Some(n.trim())).map(str::to_owned))
            .collect()
    })
}

fn number(tok: &str, consts: &HashMap<String, String>) -> Option<f64> {
    let t = consts.get(tok.trim()).map_or(tok.trim(), String::as_str);
    t.parse().ok()
}

/// The `(op, class)` rows of `spec`'s `CASES` table in `src`; `parity` is `_device_parity.py`.
pub(super) fn case_rows(
    spec: &Spec,
    src: &str,
    parity: &str,
) -> Result<Vec<(String, Class)>, String> {
    let f = spec.file;
    let src = strip_comments(src);
    let consts = constants(&src);
    let cols = columns(&src).ok_or(format!("{f}: no parametrize header over CASES"))?;
    let at = |n: &[&str]| cols.iter().position(|c| n.contains(&c.as_str()));
    let name = at(&["axis", "name"]).ok_or(format!("{f}: no axis/name column in {cols:?}"))?;
    let tol = at(&["rtol", "tol"]).ok_or(format!("{f}: no rtol/tol column in {cols:?}"))?;
    let labels = ["physics_registry", "core_library", "twin_native"];
    let lit = |t: &str| unquote(consts.get(t.trim()).map_or(t, String::as_str)).map(str::to_owned);
    let default: Vec<String> = consts
        .values()
        .filter_map(|v| unquote(v))
        .filter(|v| labels.contains(v))
        .map(str::to_owned)
        .collect();
    let body = assigned(&src, "CASES").ok_or(format!("{f}: no CASES = [...] table"))?;
    let mut rows = Vec::new();
    for row in split_top(body, ',') {
        let inner = row.strip_prefix('(').and_then(|r| r.strip_suffix(')'));
        let fields = split_top(
            inner.ok_or(format!("{f}: a CASES row is not a tuple: {row}"))?,
            ',',
        );
        if fields.len() != cols.len() {
            return Err(format!(
                "{f}: a row of {} fields under {} columns: {row}",
                fields.len(),
                cols.len()
            ));
        }
        let op = lit(fields[name]).ok_or(format!("{f}: an op name that is not a string: {row}"))?;
        let key = if spec.degrade {
            let src = match at(&["source"]) {
                Some(s) => lit(fields[s]),
                None if default.len() == 1 => Some(default[0].clone()),
                None => None,
            };
            format!(
                "degrade:{}/{op}",
                src.ok_or(format!("{f}: no source for {row}"))?
            )
        } else {
            format!("stage:{op}")
        };
        let t = fields[tol];
        let class = if unquote(t) == Some("ulp") {
            let c = spec
                .ulp
                .ok_or(format!("{f}: an \"ulp\" tolerance with no constant: {row}"))?;
            let n = number(c, &constants(parity))
                .ok_or(format!("{f}: {c} is not in _device_parity.py"))?;
            Class::UlpBound(n as u32)
        } else {
            match number(t, &consts).ok_or(format!("{f}: an unread tolerance {t}: {row}"))? {
                x if x == 0.0 && spec.zero_bitwise => Class::Bitwise,
                x => Class::RelPeak(x),
            }
        };
        rows.push((key, class));
    }
    if rows.is_empty() {
        return Err(format!("{f}: an empty CASES table"));
    }
    Ok(rows)
}

/// The rows of `_heads_cases.py`'s `BITWISE` set, `TOLERANCE` (ulps) and `ATOL` (of the peak).
pub(super) fn heads_rows(src: &str) -> Result<Vec<(String, Class)>, String> {
    let src = strip_comments(src);
    let table = |n: &str| assigned(&src, n).ok_or(format!("_heads_cases.py: no {n} table"));
    let mut rows = Vec::new();
    for item in split_top(table("BITWISE")?, ',') {
        let n = unquote(item).ok_or(format!("_heads_cases.py: BITWISE item {item}"))?;
        rows.push((format!("stage:{n}"), Class::Bitwise));
    }
    for (t, ulp) in [("TOLERANCE", true), ("ATOL", false)] {
        for item in split_top(table(t)?, ',') {
            let kv = split_top(item, ':');
            let (k, v) = match kv.as_slice() {
                [k, v] => (unquote(k), v.parse::<f64>().ok()),
                _ => (None, None),
            };
            let (Some(k), Some(v)) = (k, v) else {
                return Err(format!("_heads_cases.py: {t} item {item}"));
            };
            let class = if ulp {
                Class::UlpBound(v as u32)
            } else {
                Class::RelPeak(v)
            };
            rows.push((format!("stage:{k}"), class));
        }
    }
    Ok(rows)
}
