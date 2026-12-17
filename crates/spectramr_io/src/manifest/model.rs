//! `Manifest` and the strict reader: version first, then every key of the file.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::{self, Value};
use super::check::check_obj;
use super::digest::sha256_hex;
use super::record::Record;
use super::schema::{DATASET, LAYOUT};
use super::strict::{Fields, array, bad, string};
use super::validate::validate;
use super::write::records_text;

pub const VERSION: &str = "1";
pub const TOOL: &str = "spectramr_io.manifest";

#[derive(Clone, Debug, PartialEq)]
pub struct Generated {
    pub crate_version: String,
    pub created_utc: String,
    pub tree_sha256: String,
    pub records_sha256: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub dataset: Value,
    pub layout: Value,
    pub data_root: String,
    pub records: Vec<Record>,
    pub generated: Generated,
}

pub fn records_digest(records: &[Record]) -> Result<String> {
    Ok(sha256_hex(&[records_text(records)?.as_bytes()]))
}

fn version_check(root: &Value, file: &str) -> Result<()> {
    let Value::Obj(items) = root else {
        return bad(file, "a manifest is a JSON object");
    };
    match items.iter().find(|(k, _)| k == "manifest_version") {
        Some((_, Value::Str(v))) if v == VERSION => Ok(()),
        found => {
            let got = found.map_or("absent".to_owned(), |(_, v)| match v {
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

fn generated(v: &Value, path: &str) -> Result<Generated> {
    let mut f = Fields::new(v, path)?;
    let mut get = |k: &'static str| -> Result<String> {
        Ok(string(f.req(k)?, &format!("{path}.{k}"))?.to_owned())
    };
    let tool = get("tool")?;
    if tool != TOOL {
        return bad(path, format!("tool {tool:?} is not {TOOL:?}"));
    }
    let g = Generated {
        crate_version: get("crate_version")?,
        created_utc: get("created_utc")?,
        tree_sha256: get("tree_sha256")?,
        records_sha256: get("records_sha256")?,
    };
    f.finish()?;
    Ok(g)
}

/// The manifest in `text`; `file` names it in every message. Reads no other file.
pub fn parse(text: &str, file: &str) -> Result<Manifest> {
    let root = py_json::parse(text).map_err(|e| Error::Value(format!("manifest {file}: {e}")))?;
    version_check(&root, file)?;
    let body = || -> Result<Manifest> {
        let mut f = Fields::new(&root, "manifest")?;
        f.req("manifest_version")?;
        let dataset = f.req("dataset")?;
        check_obj(dataset, DATASET, "dataset")?;
        let layout = f.req("layout")?;
        check_obj(layout, LAYOUT, "layout")?;
        let data_root = string(f.req("data_root")?, "data_root")?.to_owned();
        let records = array(f.req("records")?, "records")?
            .iter()
            .enumerate()
            .map(|(i, r)| Record::from_value(r, &format!("records[{i}]")))
            .collect::<Result<Vec<_>>>()?;
        let generated = generated(f.req("generated")?, "generated")?;
        f.finish()?;
        let m = Manifest {
            dataset: dataset.clone(),
            layout: layout.clone(),
            data_root,
            records,
            generated,
        };
        validate(&m)?;
        Ok(m)
    };
    body().map_err(|e| Error::Value(format!("manifest {file}: {e}")))
}
