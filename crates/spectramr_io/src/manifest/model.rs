//! `Manifest` and the strict reader: version first, then every key of the file.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::{self, Value};
use super::check::check_obj;
use super::digest::{ALGORITHM, hex};
use super::record::Record;
use super::schema::{DATASET, GENERATED, LAYOUT};
use super::strict::{bad, split_object, string};
use super::validate::validate_rows;
use super::vocab::BUILDER;
use super::write::records_text;

pub const VERSION: &str = "1";
pub const TOOL: &str = "spectramr_io.manifest";

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub dataset: Value,
    pub layout: Value,
    pub data_root: String,
    pub records: Vec<Record>,
    /// tool, crate_version, created_utc, builder, tree_digest, exclude_dirs, records_digest, digest_algorithm.
    pub generated: Value,
}

impl Manifest {
    pub fn records_digest(&self) -> &str {
        self.generated.str_at("records_digest").unwrap_or_default()
    }

    pub fn tree_digest(&self) -> &str {
        self.generated.str_at("tree_digest").unwrap_or_default()
    }

    pub fn kind(&self) -> &str {
        self.dataset.str_at("kind").unwrap_or_default()
    }
}

/// The digest of the record table: the one place it is rendered and hashed.
pub fn records_digest(records: &[Record]) -> Result<String> {
    Ok(hex(records_text(records)?.as_bytes()))
}

/// Which builder made a manifest, and so what `tree_digest` covers: every file the walk found
/// under the root (`Scan`), or only the files the rows name (`FromFiles`, `FromPairs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Builder {
    Scan,
    FromFiles,
    FromPairs,
}

impl Builder {
    pub fn name(self) -> &'static str {
        BUILDER.items[self as usize]
    }
}

/// The `generated` block of a manifest built now; `exclude_dirs` are the root-relative
/// directories the walk left out of `tree_digest`.
pub fn generated(
    created_utc: &str,
    builder: Builder,
    (tree_digest, records_digest): (&str, &str),
    exclude_dirs: &[String],
) -> Value {
    let s = |x: &str| Value::Str(x.to_owned());
    Value::Obj(
        [
            ("tool", s(TOOL)),
            ("crate_version", s(env!("CARGO_PKG_VERSION"))),
            ("created_utc", s(created_utc)),
            ("builder", s(builder.name())),
            ("tree_digest", s(tree_digest)),
            (
                "exclude_dirs",
                Value::Arr(exclude_dirs.iter().map(|x| s(x)).collect()),
            ),
            ("records_digest", s(records_digest)),
            ("digest_algorithm", s(ALGORITHM)),
        ]
        .map(|(k, v)| (k.to_owned(), v))
        .to_vec(),
    )
}

fn version_check(root: &Value, file: &str) -> Result<()> {
    let Value::Obj(_) = root else {
        return bad(file, "a manifest is a JSON object");
    };
    match root.get("manifest_version") {
        Some(Value::Str(v)) if v == VERSION => Ok(()),
        found => {
            let got = found.map_or("absent".to_owned(), |v| match v {
                Value::Str(s) => format!("{s:?}"),
                Value::Num(_, t) => t.clone(),
                _ => "a non-string".to_owned(),
            });
            Err(Error::Value(format!(
                "manifest {file}: unsupported manifest_version {got}; only \"{VERSION}\" is read, \
                 regenerate it with `manifest_build`"
            )))
        }
    }
}

const TOP: [&str; 6] = [
    "manifest_version",
    "dataset",
    "layout",
    "data_root",
    "records",
    "generated",
];

fn body(root: Value) -> Result<Manifest> {
    let top = || "manifest".to_owned();
    let mut slots = split_object(root, &TOP, &top)?.into_iter();
    let mut next = |key: &str| {
        slots.next().flatten().map_or_else(
            || bad(&format!("manifest.{key}"), "required key is missing"),
            Ok,
        )
    };
    next("manifest_version")?;
    let dataset = next("dataset")?;
    let layout = next("layout")?;
    let data_root = string(&next("data_root")?, "data_root")?.to_owned();
    let Value::Arr(rows) = next("records")? else {
        return bad("records", "expected an array");
    };
    let generated = next("generated")?;
    // A key set that moved between crate versions is a stale file, not a typo.
    let stale = |e: Error| {
        let by = generated
            .str_at("crate_version")
            .map_or(String::new(), |v| {
                format!(" (written by crate_version {v:?})")
            });
        Error::Value(format!(
            "{e}; the key set differs from this crate's{by}; regenerate it with `manifest_build`"
        ))
    };
    check_obj(&dataset, DATASET, "dataset").map_err(stale)?;
    check_obj(&layout, LAYOUT, "layout")?;
    check_obj(&generated, GENERATED, "generated").map_err(stale)?;
    let records = rows
        .into_iter()
        .enumerate()
        .map(|(i, r)| Record::from_value(r, &|| format!("records[{i}]")))
        .collect::<Result<Vec<_>>>()?;
    let m = Manifest {
        dataset,
        layout,
        data_root,
        records,
        generated,
    };
    for (key, want) in [("tool", TOOL), ("digest_algorithm", ALGORITHM)] {
        let got = m.generated.str_at(key).unwrap_or_default();
        if got != want {
            return bad(
                &format!("generated.{key}"),
                format!("{got:?} is not {want:?}"),
            );
        }
    }
    validate_rows(&m)?;
    let digest = records_digest(&m.records)?;
    if digest != m.records_digest() {
        return bad(
            "generated.records_digest",
            format!(
                "{} but the records hash to {digest}; the file was edited after it was written",
                m.records_digest()
            ),
        );
    }
    Ok(m)
}

/// The manifest in `text`; `file` names it in every message. Reads no other file.
pub fn parse(text: &str, file: &str) -> Result<Manifest> {
    let root = py_json::parse(text).map_err(|e| Error::Value(format!("manifest {file}: {e}")))?;
    version_check(&root, file)?;
    body(root).map_err(|e| Error::Value(format!("manifest {file}: {e}")))
}
