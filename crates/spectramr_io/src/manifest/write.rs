//! The canonical bytes of a manifest: `json.dumps` spacing, the keys in schema order, one
//! record per line. Reading these bytes and writing the result again gives them back.

use super::super::core::error::Result;
use super::super::core::py_json::{self, Value, float_repr};
use super::check::check_obj;
use super::model::{Manifest, TOOL, VERSION};
use super::record::Record;
use super::schema::{DATASET, Field, LAYOUT};
use super::validate::validate;

pub fn dump(v: &Value, out: &mut String) -> Result<()> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        // An integer keeps its digits (a nanosecond stamp is past 2**53); any other number is its repr.
        Value::Num(_, t) if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) => {
            out.push_str(t)
        }
        Value::Num(x, _) => float_repr(*x, out)?,
        Value::Str(s) => py_json::string(s, out),
        Value::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out)?;
            }
            out.push(']');
        }
        Value::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json::string(k, out);
                out.push_str(": ");
                dump(x, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// `v` with the keys of `spec` in schema order, nested objects too (roles keep their order).
pub fn ordered(v: &Value, spec: &[Field]) -> Value {
    use super::schema::Kind;
    let Value::Obj(items) = v else {
        return v.clone();
    };
    let get = |k: &str| items.iter().find(|(n, _)| n == k).map(|(_, x)| x);
    Value::Obj(
        spec.iter()
            .filter_map(|f| {
                let x = get(f.key)?;
                let x = match &f.kind {
                    Kind::Obj(inner) => ordered(x, inner),
                    _ => x.clone(),
                };
                Some((f.key.to_owned(), x))
            })
            .collect(),
    )
}

/// The records as the JSON array both the file and `records_sha256` are made of.
pub fn records_text(records: &[Record]) -> Result<String> {
    let mut out = String::from("[");
    for (i, r) in records.iter().enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        r.write(&mut out)?;
    }
    out.push(']');
    Ok(out)
}

fn block(key: &str, v: &Value, out: &mut String) -> Result<()> {
    out.push_str(",\n");
    py_json::string(key, out);
    out.push_str(": ");
    dump(v, out)
}

/// The bytes of `m`; a manifest the reader would refuse is refused here, not written.
pub fn manifest_text(m: &Manifest) -> Result<String> {
    check_obj(&m.dataset, DATASET, "dataset")?;
    check_obj(&m.layout, LAYOUT, "layout")?;
    validate(m)?;
    render(m)
}

/// The bytes of `m` with no check: what tests plant violations through.
pub(super) fn render(m: &Manifest) -> Result<String> {
    let mut out = format!("{{\"manifest_version\": \"{VERSION}\"");
    block("dataset", &ordered(&m.dataset, DATASET), &mut out)?;
    block("layout", &ordered(&m.layout, LAYOUT), &mut out)?;
    block("data_root", &Value::Str(m.data_root.clone()), &mut out)?;
    out.push_str(",\n\"records\": ");
    out.push_str(&records_text(&m.records)?);
    let g = &m.generated;
    let generated = Value::Obj(
        [
            ("tool", TOOL),
            ("crate_version", &g.crate_version),
            ("created_utc", &g.created_utc),
            ("tree_sha256", &g.tree_sha256),
            ("records_sha256", &g.records_sha256),
        ]
        .map(|(k, v)| (k.to_owned(), Value::Str(v.to_owned())))
        .to_vec(),
    );
    block("generated", &generated, &mut out)?;
    out.push_str("}\n");
    Ok(out)
}
