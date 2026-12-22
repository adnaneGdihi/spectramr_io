//! The check of a serialised `PlaneSpec` (`spectramr.data.plane_spec.spec`): the bytes must be
//! the canonical text, version 1, with every section present; the sections Rust reads (datasets,
//! chain, collate, rules, writers) must have exactly their keys, the others only be objects (their
//! keys belong to the Python owner records). The digest is blake2b-256 of the bytes as Python
//! computes it. One walk collects every kind, option and rule id, which `validate` then looks up
//! in `plane_table()`. Peak memory: the value tree, O(input), plus the table (a few hundred rows).

use super::super::plan::canonical_json::{self, Value};
use super::Refusal;
use super::table::{Row, plane_table};
use std::borrow::Cow;
use std::collections::BTreeMap;

pub const VERSION_KEY: &str = "plane_spec";
pub const VERSION: &str = "1";
const SECTIONS: [&str; 9] = [
    "chain",
    "collate",
    "datasets",
    "loader",
    "patches",
    "precision",
    "rules",
    "seeds",
    "writers",
];
const ROLES: [&str; 4] = ["inference", "test", "train", "validation"];
const CHAIN: [&str; 5] = ["coil", "config", "normalization", "owner_role", "stages"];
const STAGE: [&str; 5] = ["kind", "options", "placement", "slot", "stages"];
/// Rust reads `kind`, `options` and `route`; `declared` and `roles` only feed the digest.
const DATASET: [&str; 5] = ["declared", "kind", "options", "roles", "route"];
const WRITER: [&str; 2] = ["kind", "options"];
const COLLATE: [&str; 2] = ["by_role", "strategy"];
/// Sections Rust does not read: Python's owner records decide their keys.
const RECORDS: [&str; 4] = ["loader", "patches", "precision", "seeds"];

type Map<'a> = [(Cow<'a, str>, Value<'a>)];
type Res<T> = std::result::Result<T, Refusal>;

fn shape(path: &str, why: &str) -> Refusal {
    Refusal::new("spec", path, None, why)
}

/// The members of `v`, which must be an object with exactly the keys `want` (sorted).
fn exact<'v, 'a>(v: &'v Value<'a>, path: &str, want: &[&str]) -> Res<&'v Map<'a>> {
    let Value::Object(m) = v else {
        return Err(shape(path, "not an object"));
    };
    if let Some((k, _)) = m.iter().find(|(k, _)| !want.contains(&k.as_ref())) {
        let why = format!("unknown key; expected {want:?}");
        return Err(Refusal::new("spec", path, Some(k), why));
    }
    if let Some(k) = want.iter().find(|w| v.get(w).is_none()) {
        return Err(Refusal::new("spec", path, Some(k), "key missing"));
    }
    Ok(m)
}

fn array<'v, 'a>(v: &'v Value<'a>, path: &str) -> Res<&'v [Value<'a>]> {
    match v {
        Value::Array(a) => Ok(a),
        _ => Err(shape(path, "not an array")),
    }
}

fn text<'v>(v: &'v Value<'_>, path: &str) -> Res<&'v str> {
    v.as_str().ok_or_else(|| shape(path, "not a string"))
}

fn object<'v, 'a>(v: &'v Value<'a>, path: &str) -> Res<&'v Map<'a>> {
    match v {
        Value::Object(m) => Ok(m),
        _ => Err(shape(path, "not an object")),
    }
}

/// One kind the spec names, with its option names, in the order `validate` checks them.
pub struct Item {
    pub area: &'static str,
    pub kind: String,
    /// `(name, value)`; the value only when it is text, as the option picking a member is.
    pub options: Vec<(String, Option<String>)>,
}

/// An item `{kind, options, ...}` with exactly `keys`.
fn item(v: &Value<'_>, path: &str, area: &'static str, keys: &[&str]) -> Res<Item> {
    exact(v, path, keys)?;
    let kind = text(
        v.get("kind").unwrap_or(&Value::Null),
        &format!("{path}.kind"),
    )?;
    let options = object(
        v.get("options").unwrap_or(&Value::Null),
        &format!("{path}.options"),
    )?;
    Ok(Item {
        area,
        kind: kind.to_owned(),
        options: options
            .iter()
            .map(|(k, v)| (k.to_string(), v.as_str().map(str::to_owned)))
            .collect(),
    })
}

/// Each stage of `parent.stages`, depth first (a `Compose` or `OneOf` holds its members).
fn stages(parent: &Value<'_>, path: &str, out: &mut Vec<Item>) -> Res<()> {
    let list = array(parent.get("stages").unwrap_or(&Value::Null), path)?;
    for (i, s) in list.iter().enumerate() {
        let at = format!("{path}.stages[{i}]");
        out.push(item(s, &at, "stage", &STAGE)?);
        text(s.get("slot").unwrap_or(&Value::Null), &format!("{at}.slot"))?;
        stages(s, &at, out)?;
    }
    Ok(())
}

/// The parsed spec: the digest of its bytes, its rule values and the items it names.
pub struct Checked {
    pub digest: String,
    /// `(id, value)`; `None` when the value is neither text nor an int.
    pub rules: Vec<(String, Option<String>)>,
    pub items: Vec<Item>,
}

/// The canonical form, version and section shapes of `bytes`, and their digest.
pub fn parse(bytes: &[u8]) -> Res<Checked> {
    let value = canonical_json::parse(bytes).map_err(|e| {
        let why = format!("not canonical JSON: {} at byte {}", e.what, e.offset);
        Refusal::new("spec", "canonical", None, why)
    })?;
    let Value::Object(top) = &value else {
        return Err(shape(VERSION_KEY, "no version key; not a plane spec"));
    };
    match value.get(VERSION_KEY) {
        None => return Err(shape(VERSION_KEY, "no version key; not a plane spec")),
        Some(Value::Int(v)) if *v == VERSION => {}
        Some(v) => {
            let why = format!("version {v:?}; this build reads {VERSION}");
            return Err(shape("version", &why));
        }
    }
    if let Some((k, _)) = top
        .iter()
        .find(|(k, _)| k != VERSION_KEY && !SECTIONS.contains(&k.as_ref()))
    {
        let why = format!("unknown top-level key; known: {SECTIONS:?}");
        return Err(shape(k, &why));
    }
    if let Some(k) = SECTIONS.iter().find(|s| value.get(s).is_none()) {
        return Err(shape(k, "section missing"));
    }
    let (rules, items) = sections(&value)?;
    let digest = blake2b_simd::Params::new()
        .hash_length(32)
        .hash(bytes)
        .to_hex()
        .to_string();
    Ok(Checked {
        digest,
        rules,
        items,
    })
}

fn section<'v, 'a>(top: &'v Value<'a>, name: &str) -> &'v Value<'a> {
    top.get(name).unwrap_or(&Value::Null)
}

type Sections = (Vec<(String, Option<String>)>, Vec<Item>);

fn sections(top: &Value<'_>) -> Res<Sections> {
    let rules = object(section(top, "rules"), "rules")?
        .iter()
        .map(|(id, v)| (id.to_string(), rule_value(v).map(str::to_owned)))
        .collect();
    let mut items = Vec::new();
    for (i, d) in array(section(top, "datasets"), "datasets")?
        .iter()
        .enumerate()
    {
        let path = format!("datasets[{i}]");
        items.push(item(d, &path, "dataset", &DATASET)?);
        text(
            d.get("route").unwrap_or(&Value::Null),
            &format!("{path}.route"),
        )?;
    }
    for (role, plan) in exact(section(top, "chain"), "chain", &ROLES)? {
        let path = format!("chain.{role}");
        exact(plan, &path, &CHAIN)?;
        stages(plan, &path, &mut items)?;
    }
    let collate = section(top, "collate");
    exact(collate, "collate", &COLLATE)?;
    let strategy = text(
        collate.get("strategy").unwrap_or(&Value::Null),
        "collate.strategy",
    )?;
    items.push(Item {
        area: "collate",
        kind: strategy.to_owned(),
        options: Vec::new(),
    });
    for (i, w) in array(section(top, "writers"), "writers")?
        .iter()
        .enumerate()
    {
        items.push(item(w, &format!("writers[{i}]"), "writer", &WRITER)?);
    }
    for name in RECORDS {
        object(section(top, name), name)?;
    }
    Ok((rules, items))
}

type Index<'t> = BTreeMap<(&'static str, &'t str), &'t Row>;

fn lookup<'t>(index: &Index<'t>, area: &'static str, kind: &str) -> Res<&'t Row> {
    if !index.keys().any(|(a, _)| *a == area) {
        let why = format!("the listing has no {area:?} area: it is not yet listed in Rust");
        return Err(Refusal::new(area, kind, None, why));
    }
    let Some(row) = index.get(&(area, kind)) else {
        let known: Vec<&str> = index
            .keys()
            .filter(|(a, _)| *a == area)
            .map(|k| k.1)
            .collect();
        let why = format!("unknown {area} kind; known: {known:?}");
        return Err(Refusal::new(area, kind, None, why));
    };
    if !row.status.serves() {
        let why = row
            .reason
            .clone()
            .unwrap_or_else(|| format!("status {:?}", row.status.label()));
        return Err(Refusal::new(area, kind, None, why));
    }
    Ok(row)
}

/// `it` against its row: a required option missing (the kind's, then its member's), then an
/// option the row does not list.
fn check(index: &Index<'_>, it: &Item) -> Res<()> {
    let (area, kind) = (it.area, it.kind.as_str());
    let options: Vec<&str> = it.options.iter().map(|o| o.0.as_str()).collect();
    let row = lookup(index, area, kind)?;
    if let Some(r) = row.required.iter().find(|r| !options.contains(&r.as_str())) {
        return Err(Refusal::new(
            area,
            kind,
            Some(r.as_str()),
            "required option missing",
        ));
    }
    if let Some((option, why)) = row.members.as_ref().and_then(|m| m.fault(&it.options)) {
        return Err(Refusal::new(area, kind, Some(option), why));
    }
    let Some(valid) = &row.options else {
        return match options.first() {
            None => Ok(()),
            Some(o) => {
                let why = "the options of this kind are not yet listed in Rust";
                Err(Refusal::new(area, kind, Some(o), why))
            }
        };
    };
    match options.iter().find(|o| !valid.iter().any(|v| v == *o)) {
        None => Ok(()),
        Some(o) => {
            let why = format!("unknown option; valid: {valid:?}");
            Err(Refusal::new(area, kind, Some(o), why))
        }
    }
}

fn rule_value<'v>(v: &'v Value<'_>) -> Option<&'v str> {
    match v {
        Value::Str(s) => Some(s),
        Value::Int(t) => Some(t),
        _ => None,
    }
}

/// Every rule, kind and option of a parsed spec against `table`: rules first, then the items in
/// spec order (datasets, chain stages, collate, writers).
pub fn validate(spec: &Checked, table: &[Row]) -> Res<()> {
    let index: Index<'_> = table
        .iter()
        .map(|r| ((r.area, r.kind.as_str()), r))
        .collect();
    for (id, given) in &spec.rules {
        let row = lookup(&index, "rule", id)?;
        let ok = row
            .options
            .as_ref()
            .is_some_and(|c| given.as_ref().is_some_and(|g| c.iter().any(|x| x == g)));
        if !ok {
            let why = format!(
                "value not served; served: {:?}",
                row.options.as_deref().unwrap_or(&[])
            );
            let shown = given.as_deref().unwrap_or("<not a text or int>");
            return Err(Refusal::new("rule", id, Some(shown), why));
        }
    }
    for it in &spec.items {
        check(&index, it)?;
    }
    Ok(())
}

/// `bytes` parsed and validated against `plane_table()`; its digest.
pub fn plane_spec_check(bytes: &[u8]) -> Res<String> {
    let checked = parse(bytes)?;
    validate(&checked, &plane_table())?;
    Ok(checked.digest)
}
