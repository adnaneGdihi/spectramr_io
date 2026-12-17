//! One row of the manifest: an addressable unit, its identity and where its bytes are. The
//! `record!` list below is the one table of the columns: it makes the struct, the key list, the
//! strict reader, the writer and the cell view the bindings and the split columns read.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::{self, Value, float_repr};
use super::super::datasets::index::Entry;
use super::strict::split_object;

/// One cell of a row, borrowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cellref<'a> {
    Str(&'a str),
    UInt(u64),
    Num(f64),
    Absent,
}

trait Cell: Sized {
    fn take(v: Option<Value>) -> std::result::Result<Self, String>;
    fn view(&self) -> Cellref<'_>;
}

const MISSING: &str = "required key is missing";

impl Cell for String {
    fn take(v: Option<Value>) -> std::result::Result<Self, String> {
        match v {
            None => Err(MISSING.into()),
            Some(Value::Str(s)) if s.is_empty() => Err("must not be empty".into()),
            Some(Value::Str(s)) => Ok(s),
            Some(_) => Err("expected a string".into()),
        }
    }

    fn view(&self) -> Cellref<'_> {
        Cellref::Str(self)
    }
}

impl Cell for Option<String> {
    fn take(v: Option<Value>) -> std::result::Result<Self, String> {
        match v {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Str(s)) => Ok(Some(s)),
            Some(_) => Err("expected a string or null".into()),
        }
    }

    fn view(&self) -> Cellref<'_> {
        self.as_deref().map_or(Cellref::Absent, Cellref::Str)
    }
}

fn uint(v: Value) -> std::result::Result<u64, String> {
    match v {
        Value::Num(_, t) => t
            .parse()
            .map_err(|_| format!("expected a non-negative integer, got {t}")),
        _ => Err("expected a non-negative integer".into()),
    }
}

impl Cell for u64 {
    fn take(v: Option<Value>) -> std::result::Result<Self, String> {
        uint(v.ok_or(MISSING)?)
    }

    fn view(&self) -> Cellref<'_> {
        Cellref::UInt(*self)
    }
}

impl Cell for Option<u64> {
    fn take(v: Option<Value>) -> std::result::Result<Self, String> {
        v.filter(|v| *v != Value::Null).map(uint).transpose()
    }

    fn view(&self) -> Cellref<'_> {
        self.map_or(Cellref::Absent, Cellref::UInt)
    }
}

impl Cell for Option<f64> {
    fn take(v: Option<Value>) -> std::result::Result<Self, String> {
        match v {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Num(x, _)) if x.is_finite() => Ok(Some(x)),
            Some(_) => Err("expected a finite number or null".into()),
        }
    }

    fn view(&self) -> Cellref<'_> {
        self.map_or(Cellref::Absent, Cellref::Num)
    }
}

macro_rules! record {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct Record { $(pub $name: $ty),+ }

        /// The column names, in the order they are written.
        pub const FIELDS: &[&str] = &[$(stringify!($name)),+];

        impl Record {
            /// A row from its JSON object; an unknown key, a missing required one or a wrong
            /// type raises with `at()` and the key.
            pub fn from_value(v: Value, at: &dyn Fn() -> String) -> Result<Self> {
                let mut slots = split_object(v, FIELDS, at)?.into_iter();
                Ok(Record { $($name: <$ty as Cell>::take(slots.next().flatten())
                    .map_err(|e| Error::Value(format!("{}.{}: {e}", at(), stringify!($name))))?),+ })
            }

            /// The cells, in `FIELDS` order.
            pub fn cells(&self) -> [Cellref<'_>; FIELDS.len()] {
                [$(<$ty as Cell>::view(&self.$name)),+]
            }
        }
    };
}

record! {
    id: String,
    subject_id: String,
    path: String,
    contrast: String,
    session: Option<String>,
    site: Option<String>,
    repetition: Option<String>,
    slice: Option<u64>,
    n_slices: Option<u64>,
    target_path: Option<String>,
    target_contrast: Option<String>,
    pairing_status: Option<String>,
    split_hint: Option<String>,
    field_strength: Option<f64>,
    coil_map_path: Option<String>,
    qc: Option<String>,
    size_bytes: u64,
    mtime_ns: u64,
}

/// The crate's split column each record column feeds, by `KEY_NAMES` name; `None` is a column a
/// manifest row has no source for.
pub const SPLIT_COLUMNS: [(&str, Option<&str>); 13] = [
    ("subject_id", Some("subject_id")),
    ("patient_id", None),
    ("subject", None),
    ("relative_path", None),
    ("primary_path", None),
    ("file_id", None),
    ("path", Some("path")),
    ("file", None),
    ("input", None),
    ("site", Some("site")),
    ("input_contrast", Some("contrast")),
    ("target_contrast", Some("target_contrast")),
    ("split_hint", Some("split_hint")),
];

impl Record {
    /// The row as one JSON object in `FIELDS` order; an absent optional is omitted.
    pub fn write(&self, out: &mut String) -> Result<()> {
        out.push('{');
        let mut first = true;
        for (name, cell) in FIELDS.iter().zip(self.cells()) {
            if cell == Cellref::Absent {
                continue;
            }
            if !std::mem::take(&mut first) {
                out.push_str(", ");
            }
            py_json::string(name, out);
            out.push_str(": ");
            match cell {
                Cellref::Str(s) => py_json::string(s, out),
                Cellref::UInt(n) => out.push_str(&n.to_string()),
                Cellref::Num(x) => float_repr(x, out)?,
                Cellref::Absent => {}
            }
        }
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

    /// The index entry of this row: its file, its slice, the subject as the group the split
    /// keeps together, and the target and coil-map files by role. `derived` and `meta` are the
    /// reader's to fill.
    pub fn entry(&self) -> Entry {
        let mut e = Entry::new(self.path.clone(), self.slice.map(|s| s as i64));
        e.group = self.subject_id.clone();
        for (role, p) in [
            ("target", &self.target_path),
            ("coil_map", &self.coil_map_path),
        ] {
            if let Some(p) = p {
                e.links.push((role.to_owned(), p.clone()));
            }
        }
        e
    }
}
