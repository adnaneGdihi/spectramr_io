//! One row of the manifest: an addressable unit, its identity and where its bytes are.

use super::super::core::error::Result;
use super::super::core::py_json::{self, Value, float_repr};
use super::strict::{Fields, bad, opt_float, opt_string, opt_uint, string, uint};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Record {
    pub id: String,
    pub subject_id: String,
    pub path: String,
    pub contrast: String,
    pub session: Option<String>,
    pub site: Option<String>,
    pub repetition: Option<String>,
    pub slice: Option<u64>,
    pub n_slices: Option<u64>,
    pub target_path: Option<String>,
    pub target_contrast: Option<String>,
    pub pairing_status: Option<String>,
    pub split_hint: Option<String>,
    pub field_strength: Option<f64>,
    pub coil_map_path: Option<String>,
    pub qc: Option<String>,
    pub size_bytes: u64,
    pub mtime_ns: u64,
}

fn text(f: &mut Fields<'_>, key: &'static str) -> Result<Option<String>> {
    let p = f.path(key);
    f.opt(key)
        .map_or(Ok(None), |v| opt_string(v, &p))
        .map(|s| s.map(str::to_owned))
}

fn number(f: &mut Fields<'_>, key: &'static str) -> Result<Option<u64>> {
    let p = f.path(key);
    f.opt(key).map_or(Ok(None), |v| opt_uint(v, &p))
}

fn required(f: &mut Fields<'_>, key: &'static str) -> Result<String> {
    let p = f.path(key);
    match string(f.req(key)?, &p)? {
        "" => bad(&p, "must not be empty"),
        s => Ok(s.to_owned()),
    }
}

impl Record {
    pub fn from_value(v: &Value, path: &str) -> Result<Self> {
        let mut f = Fields::new(v, path)?;
        let r = Record {
            id: required(&mut f, "id")?,
            subject_id: required(&mut f, "subject_id")?,
            path: required(&mut f, "path")?,
            contrast: required(&mut f, "contrast")?,
            session: text(&mut f, "session")?,
            site: text(&mut f, "site")?,
            repetition: text(&mut f, "repetition")?,
            slice: number(&mut f, "slice")?,
            n_slices: number(&mut f, "n_slices")?,
            target_path: text(&mut f, "target_path")?,
            target_contrast: text(&mut f, "target_contrast")?,
            pairing_status: text(&mut f, "pairing_status")?,
            split_hint: text(&mut f, "split_hint")?,
            field_strength: {
                let p = f.path("field_strength");
                f.opt("field_strength")
                    .map_or(Ok(None), |v| opt_float(v, &p))?
            },
            coil_map_path: text(&mut f, "coil_map_path")?,
            qc: text(&mut f, "qc")?,
            size_bytes: uint(f.req("size_bytes")?, &format!("{path}.size_bytes"))?,
            mtime_ns: uint(f.req("mtime_ns")?, &format!("{path}.mtime_ns"))?,
        };
        f.finish()?;
        Ok(r)
    }

    /// The row as one JSON object, keys in the order of the spec; an absent optional is omitted.
    pub fn write(&self, out: &mut String) -> Result<()> {
        out.push('{');
        let mut first = true;
        let mut key = |out: &mut String, k: &str| {
            if !std::mem::take(&mut first) {
                out.push_str(", ");
            }
            py_json::string(k, out);
            out.push_str(": ");
        };
        let strs = [
            ("id", Some(&self.id)),
            ("subject_id", Some(&self.subject_id)),
            ("path", Some(&self.path)),
            ("contrast", Some(&self.contrast)),
            ("session", self.session.as_ref()),
            ("site", self.site.as_ref()),
            ("repetition", self.repetition.as_ref()),
        ];
        for (k, v) in strs.into_iter().filter_map(|(k, v)| v.map(|v| (k, v))) {
            key(out, k);
            py_json::string(v, out);
        }
        for (k, v) in [("slice", self.slice), ("n_slices", self.n_slices)] {
            if let Some(n) = v {
                key(out, k);
                out.push_str(&n.to_string());
            }
        }
        let tail = [
            ("target_path", &self.target_path),
            ("target_contrast", &self.target_contrast),
            ("pairing_status", &self.pairing_status),
            ("split_hint", &self.split_hint),
        ];
        for (k, v) in tail
            .into_iter()
            .filter_map(|(k, v)| v.as_ref().map(|v| (k, v)))
        {
            key(out, k);
            py_json::string(v, out);
        }
        if let Some(x) = self.field_strength {
            key(out, "field_strength");
            float_repr(x, out)?;
        }
        for (k, v) in [("coil_map_path", &self.coil_map_path), ("qc", &self.qc)] {
            if let Some(v) = v {
                key(out, k);
                py_json::string(v, out);
            }
        }
        key(out, "size_bytes");
        out.push_str(&self.size_bytes.to_string());
        key(out, "mtime_ns");
        out.push_str(&self.mtime_ns.to_string());
        out.push('}');
        Ok(())
    }

    /// The paths this row names, with the key that holds each.
    pub fn paths(&self) -> impl Iterator<Item = (&'static str, &str)> {
        [
            ("path", Some(&self.path)),
            ("target_path", self.target_path.as_ref()),
            ("coil_map_path", self.coil_map_path.as_ref()),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v.as_str())))
    }
}
