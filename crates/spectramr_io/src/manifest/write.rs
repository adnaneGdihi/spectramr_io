//! The canonical bytes of a manifest: `json.dumps` spacing, the keys in schema order, one
//! record per line. Reading these bytes and writing the result again gives them back.

use super::super::core::error::Result;
use super::super::core::py_json::{self, Value, dump};
use super::check::check_obj;
use super::model::{Manifest, VERSION};
use super::schema::{DATASET, Field, GENERATED, Kind, LAYOUT};
use super::validate::validate_rows;

/// `v` with the keys of `spec` in schema order, nested objects too.
fn ordered(v: &Value, spec: &[Field]) -> Value {
    let Value::Obj(items) = v else {
        return v.clone();
    };
    Value::Obj(
        spec.iter()
            .filter_map(|f| {
                let x = &items.iter().find(|(n, _)| n == f.key)?.1;
                let x = match &f.kind {
                    Kind::Obj(inner) | Kind::Maybe(Kind::Obj(inner)) => ordered(x, inner),
                    _ => x.clone(),
                };
                Some((f.key.to_owned(), x))
            })
            .collect(),
    )
}

/// The records as the JSON array both the file and `records_digest` are made of.
pub fn records_text(records: &[super::record::Record]) -> Result<String> {
    let mut out = String::with_capacity(records.len() * 256 + 2);
    out.push('[');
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

/// The bytes of `m`; a manifest the reader would refuse is refused here, not written. The
/// record digest in `generated` is the builder's or the reader's; the reader re-proves it.
pub fn manifest_text(m: &Manifest) -> Result<String> {
    check_obj(&m.dataset, DATASET, "dataset")?;
    check_obj(&m.layout, LAYOUT, "layout")?;
    check_obj(&m.generated, GENERATED, "generated")?;
    validate_rows(m)?;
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
    block("generated", &ordered(&m.generated, GENERATED), &mut out)?;
    out.push_str("}\n");
    Ok(out)
}
