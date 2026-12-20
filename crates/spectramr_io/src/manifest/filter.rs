//! `generated.filter`: the record of a filter that cut a `from_files` manifest out of a scan.
//! The key set is `schema::FILTER`; the rules a typed block still breaks live here, so the
//! builder, the writer and the reader share one owner.

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::check::check_obj;
use super::model::Manifest;
use super::schema::GENERATED;
use super::strict::{array, bad, uint};

/// What the filter block must agree with: the builder, the rows kept and the dropped groups.
pub fn check_rules(m: &Manifest) -> Result<()> {
    let Some(f) = m.generated.get("filter") else {
        return Ok(());
    };
    let at = |k: &str| format!("generated.filter.{k}");
    let num = |k: &str| match f.get(k) {
        Some(v) => uint(v, &at(k)),
        None => bad(&at(k), "required key is missing"),
    };
    let (min_reps, scanned, kept) = (
        num("min_reps")?,
        num("records_scanned")?,
        num("records_kept")?,
    );
    if min_reps < 2 {
        return bad(
            &at("min_reps"),
            format!("{min_reps} is below 2; a group needs repetitions to be filtered"),
        );
    }
    if m.generated.str_at("builder") != Some("from_files") {
        return bad(
            "generated.filter",
            "only a from_files manifest is a filtered cut of a scan",
        );
    }
    if kept != m.records.len() as u64 {
        return bad(
            &at("records_kept"),
            format!("{kept} but the file has {} records", m.records.len()),
        );
    }
    if kept == 0 || kept > scanned {
        return bad(
            &at("records_kept"),
            format!("{kept} of {scanned} scanned records is not a cut"),
        );
    }
    let dropped = f
        .get("groups_dropped")
        .map_or(Ok(0), |v| array(v, &at("groups_dropped")).map(<[_]>::len))?;
    if (dropped == 0) != (kept == scanned) {
        return bad(
            &at("groups_dropped"),
            format!("{dropped} dropped groups but {kept} of {scanned} records kept"),
        );
    }
    match f.get("group_key") {
        Some(Value::Arr(k)) if !k.is_empty() => Ok(()),
        _ => bad(&at("group_key"), "must name the columns a group is made of"),
    }
}

/// Stamps `filter` into `m.generated` after the strict key and rule checks; raises, leaving `m`
/// unchanged, on an unknown key, a wrong type or a rule broken.
pub fn stamp(m: &mut Manifest, filter: Value) -> Result<()> {
    let Value::Obj(items) = &mut m.generated else {
        return bad("generated", "expected an object");
    };
    if items.iter().any(|(k, _)| k == "filter") {
        return bad("generated.filter", "the manifest already carries a filter");
    }
    items.push(("filter".to_owned(), filter));
    let checked = check_obj(&m.generated, GENERATED, "generated").and_then(|()| check_rules(m));
    if checked.is_err()
        && let Value::Obj(items) = &mut m.generated
    {
        items.pop();
    }
    checked
}
