//! The check of a serialised `PlaneSpec` (`spectramr.data.plane_spec.spec`): the bytes must be
//! the canonical text, version 1, with exactly each section's keys; the digest is blake2b-256 of
//! those bytes as Python computes it; then every kind, option and rule id is looked up in
//! `plane_table()`. Peak memory: the value tree, O(input), plus the table (a few hundred rows).

use super::super::core::canonical_json::{self, Value};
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
const DATASET: [&str; 4] = ["kind", "options", "roles", "route"];
const WRITER: [&str; 2] = ["kind", "options"];
#[rustfmt::skip]
const PATCH_PLAN: [&str; 8] = ["auto", "kspace_truncation", "loader_patch", "pads_smaller_slices", "post_twin_crop", "slice_size", "slice_source", "source"];
const COLLATE: [&str; 2] = ["by_role", "strategy"];
#[rustfmt::skip]
const LOADER: [&str; 4] = ["declared", "prefetch_factor", "train_sampler", "worker_options"];
#[rustfmt::skip]
const PRECISION: [&str; 7] = ["chain_entry_cast", "complex", "complex_held_as", "compute_complex", "compute_real", "mode", "real"];
#[rustfmt::skip]
const SEEDS: [&str; 8] = ["determinism", "formula", "master", "overrides", "rule_version", "split", "streams", "strict_admission"];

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

/// An item `{kind, options, ...}`: its kind and option names.
fn item<'v>(v: &'v Value<'_>, path: &str, keys: &[&str]) -> Res<(&'v str, Vec<&'v str>)> {
    exact(v, path, keys)?;
    let kind = text(
        v.get("kind").unwrap_or(&Value::Null),
        &format!("{path}.kind"),
    )?;
    let options = object(
        v.get("options").unwrap_or(&Value::Null),
        &format!("{path}.options"),
    )?;
    Ok((kind, options.iter().map(|(k, _)| k.as_ref()).collect()))
}

/// Each stage of `parent.stages`, depth first (a `Compose` or `OneOf` holds its members), with
/// its kind and option names.
fn stages<'v>(
    parent: &'v Value<'_>,
    path: &str,
    each: &mut dyn FnMut(&'v str, Vec<&'v str>) -> Res<()>,
) -> Res<()> {
    let list = array(parent.get("stages").unwrap_or(&Value::Null), path)?;
    for (i, s) in list.iter().enumerate() {
        let at = format!("{path}.stages[{i}]");
        let (kind, opts) = item(s, &at, &STAGE)?;
        text(s.get("slot").unwrap_or(&Value::Null), &format!("{at}.slot"))?;
        each(kind, opts)?;
        stages(s, &at, each)?;
    }
    Ok(())
}

/// The parsed spec: its value, the digest of its bytes, and its items by area.
pub struct Checked<'a> {
    pub value: Value<'a>,
    pub digest: String,
}

/// The canonical form, version and section shapes of `bytes`, and their digest.
pub fn parse(bytes: &[u8]) -> Res<Checked<'_>> {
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
    sections(&value)?;
    let digest = blake2b_simd::Params::new()
        .hash_length(32)
        .hash(bytes)
        .to_hex()
        .to_string();
    Ok(Checked { value, digest })
}

fn section<'v, 'a>(top: &'v Value<'a>, name: &str) -> &'v Value<'a> {
    top.get(name).unwrap_or(&Value::Null)
}

fn sections(top: &Value<'_>) -> Res<()> {
    for (i, d) in array(section(top, "datasets"), "datasets")?
        .iter()
        .enumerate()
    {
        item(d, &format!("datasets[{i}]"), &DATASET)?;
        let route = d.get("route").unwrap_or(&Value::Null);
        text(route, &format!("datasets[{i}].route"))?;
    }
    for (role, plan) in exact(section(top, "chain"), "chain", &ROLES)? {
        let path = format!("chain.{role}");
        exact(plan, &path, &CHAIN)?;
        stages(plan, &path, &mut |_, _| Ok(()))?;
    }
    exact(section(top, "patches"), "patches", &["plan"])?;
    let plan = section(top, "patches").get("plan").unwrap_or(&Value::Null);
    exact(plan, "patches.plan", &PATCH_PLAN)?;
    let collate = section(top, "collate");
    exact(collate, "collate", &COLLATE)?;
    text(
        collate.get("strategy").unwrap_or(&Value::Null),
        "collate.strategy",
    )?;
    let loader = section(top, "loader");
    exact(loader, "loader", &LOADER)?;
    let sampler = loader.get("train_sampler").unwrap_or(&Value::Null);
    exact(sampler, "loader.train_sampler", &["overrides", "shuffle"])?;
    exact(section(top, "precision"), "precision", &PRECISION)?;
    exact(section(top, "seeds"), "seeds", &SEEDS)?;
    object(section(top, "rules"), "rules")?;
    for (i, w) in array(section(top, "writers"), "writers")?
        .iter()
        .enumerate()
    {
        item(w, &format!("writers[{i}]"), &WRITER)?;
    }
    Ok(())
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

fn check(index: &Index<'_>, area: &'static str, kind: &str, options: &[&str]) -> Res<()> {
    let row = lookup(index, area, kind)?;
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

/// Every kind, option and rule of an already parsed spec against `table`.
pub fn validate(top: &Value<'_>, table: &[Row]) -> Res<()> {
    let index: Index<'_> = table
        .iter()
        .map(|r| ((r.area, r.kind.as_str()), r))
        .collect();
    for (id, v) in object(section(top, "rules"), "rules")? {
        let row = lookup(&index, "rule", id)?;
        let given = rule_value(v);
        let ok = row
            .options
            .as_ref()
            .is_some_and(|c| given.is_some_and(|g| c.iter().any(|x| x == g)));
        if !ok {
            let why = format!(
                "value not served; served: {:?}",
                row.options.as_deref().unwrap_or(&[])
            );
            return Err(Refusal::new(
                "rule",
                id,
                Some(given.unwrap_or("<not a text or int>")),
                why,
            ));
        }
    }
    for d in array(section(top, "datasets"), "datasets")? {
        let (kind, opts) = item(d, "datasets", &DATASET)?;
        check(&index, "dataset", kind, &opts)?;
    }
    for (role, plan) in object(section(top, "chain"), "chain")? {
        stages(plan, &format!("chain.{role}"), &mut |kind, opts| {
            check(&index, "stage", kind, &opts)
        })?;
    }
    let strategy = text(
        section(top, "collate")
            .get("strategy")
            .unwrap_or(&Value::Null),
        "collate",
    )?;
    check(&index, "collate", strategy, &[])?;
    for w in array(section(top, "writers"), "writers")? {
        let (kind, opts) = item(w, "writers", &WRITER)?;
        check(&index, "writer", kind, &opts)?;
    }
    Ok(())
}

/// `bytes` parsed and validated against `plane_table()`; its digest.
pub fn plane_spec_check(bytes: &[u8]) -> Res<String> {
    let checked = parse(bytes)?;
    validate(&checked.value, &plane_table())?;
    Ok(checked.digest)
}
