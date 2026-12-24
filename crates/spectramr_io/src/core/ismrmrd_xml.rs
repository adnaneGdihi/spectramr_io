//! The scalars the reader takes from the ISMRMRD XML header (schema `ismrmrd.xsd`), found on the
//! events of `xml_scan` (the one XML scanner) rather than an XML library: element text by
//! local-name path, with the ordinal of the `<encoding>` it sits in. An unknown entity or
//! malformed nesting raises. An element absent from the header is `None`; a present number that
//! does not parse raises (no silent default).

use super::error::{Error, Result};
use super::reader::{Attr, Attrs};
use super::xml_scan::{Event, Scanner};

const MAX_DEPTH: usize = 256;

/// `(path, text, encoding ordinal)` of every element holding only text, in document order.
pub(super) type Leaf = (String, String, usize);

fn bad(msg: &str) -> Error {
    Error::Value(format!("ISMRMRD XML header: {msg}"))
}

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

/// Re-prefix a scanner error so the header's callers see one message shape.
fn lift(e: Error) -> Error {
    match e {
        Error::Value(m) => bad(m.strip_prefix("XML: ").unwrap_or(&m)),
        e => e,
    }
}

pub(super) fn leaves(xml: &str) -> Result<Vec<Leaf>> {
    let mut out = Vec::new();
    let mut stack: Vec<&str> = Vec::new();
    let (mut text, mut leaf, mut enc) = (String::new(), false, 0usize);
    for ev in Scanner::new(xml) {
        match ev.map_err(lift)? {
            Event::Text(t) => text.push_str(&t),
            Event::Start { name, empty, .. } => {
                let name = local(name);
                if name.is_empty() {
                    return Err(bad("empty tag"));
                }
                if stack.len() == 1 && name == "encoding" {
                    enc += 1;
                }
                text.clear();
                leaf = !empty;
                if !empty {
                    if stack.len() >= MAX_DEPTH {
                        return Err(bad("nesting deeper than 256"));
                    }
                    stack.push(name);
                }
            }
            Event::End(name) => {
                let name = local(name);
                if stack.pop() != Some(name) {
                    return Err(bad(&format!("closing tag </{name}> does not match")));
                }
                if leaf {
                    let mut path = stack.join("/");
                    path.push('/');
                    path.push_str(name);
                    out.push((path, text.trim().to_string(), enc));
                }
                leaf = false;
                text.clear();
            }
        }
    }
    if !stack.is_empty() {
        return Err(bad(&format!("unclosed element <{}>", stack.join("/"))));
    }
    Ok(out)
}

pub(super) struct Header {
    pub(super) leaves: Vec<Leaf>,
    /// 1-based ordinal of the `<encoding>` the acquisitions reference.
    pub(super) enc: usize,
}

impl Header {
    pub(super) fn all(&self, path: &str, in_enc: bool) -> impl Iterator<Item = &str> {
        let path = format!("ismrmrdHeader/{path}");
        self.leaves
            .iter()
            .filter(move |(p, _, e)| *p == path && (!in_enc || *e == self.enc))
            .map(|(_, t, _)| t.as_str())
    }

    pub(super) fn num<T: std::str::FromStr>(path: &str, t: &str) -> Result<T> {
        t.parse()
            .map_err(|_| bad(&format!("{path} = {t:?} is not a number")))
    }

    fn float(&self, path: &str, in_enc: bool) -> Result<Attr> {
        self.all(path, in_enc)
            .next()
            .map(|t| Self::num::<f64>(path, t).map(Attr::Float))
            .unwrap_or(Ok(Attr::None))
    }

    fn floats(&self, path: &str) -> Result<Attr> {
        let v: Result<Vec<Attr>> = self
            .all(path, false)
            .map(|t| Self::num::<f64>(path, t).map(Attr::Float))
            .collect();
        Ok(Attr::List(v?))
    }

    fn text(&self, path: &str, in_enc: bool) -> Attr {
        self.all(path, in_enc).next().map_or(Attr::None, Attr::from)
    }

    /// `(x, y, z)` of an encoding-space element, `None` when it is absent.
    fn xyz(&self, path: &str, int: bool) -> Result<Attr> {
        let mut v = Vec::with_capacity(3);
        for ax in ["x", "y", "z"] {
            let p = format!("encoding/{path}/{ax}");
            match self.all(&p, true).next() {
                None => return Ok(Attr::None),
                Some(t) if int => v.push(Attr::Int(Self::num(&p, t)?)),
                Some(t) => v.push(Attr::Float(Self::num(&p, t)?)),
            }
        }
        Ok(Attr::Tuple(v))
    }
}

const LIMITS: [&str; 10] = [
    "kspace_encoding_step_0",
    "kspace_encoding_step_1",
    "kspace_encoding_step_2",
    "average",
    "slice",
    "contrast",
    "phase",
    "repetition",
    "set",
    "segment",
];

pub(super) fn check_root(leaves: &[Leaf]) -> Result<()> {
    if leaves
        .iter()
        .any(|(p, _, _)| p.starts_with("ismrmrdHeader/"))
    {
        return Ok(());
    }
    Err(bad("the root element is not <ismrmrdHeader>"))
}

pub(super) fn n_encodings(leaves: &[Leaf]) -> usize {
    leaves.iter().map(|l| l.2).max().unwrap_or(0)
}

/// The header scalars, for the encoding numbered `encoding_space_ref` (0-based, as in the
/// acquisition header).
pub fn header_attrs(xml: &str, encoding_space_ref: usize) -> Result<Attrs> {
    let leaves = leaves(xml)?;
    check_root(&leaves)?;
    let n_enc = n_encodings(&leaves);
    if encoding_space_ref >= n_enc {
        return Err(bad(&format!(
            "acquisitions reference encoding {encoding_space_ref}; the header has {n_enc}"
        )));
    }
    let h = Header {
        leaves,
        enc: encoding_space_ref + 1,
    };
    scalars(&h, n_enc)
}

/// The scalars of `header_attrs` for an already-selected encoding (all `None` when `n_enc` is 0).
pub(super) fn scalars(h: &Header, n_enc: usize) -> Result<Attrs> {
    let mut limits = Vec::new();
    for name in LIMITS {
        let mut v = Vec::with_capacity(3);
        for part in ["minimum", "maximum", "center"] {
            let p = format!("encoding/encodingLimits/{name}/{part}");
            let t = h.all(&p, true).next();
            v.push(
                t.map(|t| Header::num::<i64>(&p, t).map(Attr::Int))
                    .unwrap_or(Ok(Attr::None))?,
            );
        }
        if v.iter().any(|a| *a != Attr::None) {
            limits.push((name.to_string(), Attr::Tuple(v)));
        }
    }
    Ok(vec![
        ("n_encodings".into(), Attr::Int(n_enc as i64)),
        (
            "encoded_matrix".into(),
            h.xyz("encodedSpace/matrixSize", true)?,
        ),
        (
            "encoded_fov_mm".into(),
            h.xyz("encodedSpace/fieldOfView_mm", false)?,
        ),
        ("recon_matrix".into(), h.xyz("reconSpace/matrixSize", true)?),
        (
            "recon_fov_mm".into(),
            h.xyz("reconSpace/fieldOfView_mm", false)?,
        ),
        ("encoding_limits".into(), Attr::Dict(limits)),
        ("trajectory".into(), h.text("encoding/trajectory", true)),
        (
            "system_field_strength_T".into(),
            h.float("acquisitionSystemInformation/systemFieldStrength_T", false)?,
        ),
        ("TR".into(), h.floats("sequenceParameters/TR")?),
        ("TE".into(), h.floats("sequenceParameters/TE")?),
        ("TI".into(), h.floats("sequenceParameters/TI")?),
        (
            "flip_angle_deg".into(),
            h.floats("sequenceParameters/flipAngle_deg")?,
        ),
        (
            "patient_position".into(),
            h.text("measurementInformation/patientPosition", false),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = r#"<?xml version="1.0"?>
<!-- c --><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
 <measurementInformation><patientPosition>HFS</patientPosition></measurementInformation>
 <acquisitionSystemInformation><systemFieldStrength_T>1.5</systemFieldStrength_T></acquisitionSystemInformation>
 <encoding><encodedSpace><matrixSize><x>64</x><y>32</y><z>1</z></matrixSize></encodedSpace>
  <trajectory>cartesian</trajectory></encoding>
 <encoding><encodedSpace><matrixSize><x>8</x><y>8</y><z>1</z></matrixSize></encodedSpace>
  <trajectory><![CDATA[radial]]></trajectory></encoding>
 <sequenceParameters><TR>5</TR><TR>6.5</TR><TE>2</TE></sequenceParameters>
</ismrmrdHeader>"#;

    fn get(a: &Attrs, k: &str) -> Attr {
        a.iter()
            .find(|(n, _)| n == k)
            .map(|(_, v)| v.clone())
            .unwrap_or(Attr::None)
    }

    #[test]
    fn picks_the_referenced_encoding() {
        let a = header_attrs(XML, 1).unwrap();
        assert_eq!(get(&a, "trajectory"), Attr::from("radial"));
        assert_eq!(get(&a, "n_encodings"), Attr::Int(2));
        let a = header_attrs(XML, 0).unwrap();
        let m = Attr::Tuple(vec![Attr::Int(64), Attr::Int(32), Attr::Int(1)]);
        assert_eq!(get(&a, "encoded_matrix"), m);
        assert_eq!(
            get(&a, "TR"),
            Attr::List(vec![Attr::Float(5.0), Attr::Float(6.5)])
        );
        assert_eq!(get(&a, "TI"), Attr::List(vec![]));
        assert_eq!(get(&a, "patient_position"), Attr::from("HFS"));
        assert_eq!(get(&a, "recon_matrix"), Attr::None);
    }

    #[test]
    fn malformed_headers_raise() {
        for x in [
            "<ismrmrdHeader><a></b></ismrmrdHeader>",
            "<ismrmrdHeader>",
            "<x><y>1</y></x>",
            "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>a</x><y>1</y><z>1</z></matrixSize></encodedSpace></encoding></ismrmrdHeader>",
            "<!-- open",
        ] {
            assert!(header_attrs(x, 0).is_err(), "{x}");
        }
        assert!(header_attrs(XML, 2).is_err());
    }
}

#[cfg(test)]
#[path = "tests_ismrmrd_xml.rs"]
mod char_tests;
