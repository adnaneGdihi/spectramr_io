//! The scalars the reader takes from the ISMRMRD XML header (schema `ismrmrd.xsd`), found by a
//! small scanner rather than an XML library: element text by local-name path, with the ordinal of
//! the `<encoding>` it sits in. Comments, processing instructions, DOCTYPE and CDATA are handled;
//! malformed nesting raises. An element absent from the header is `None`; a present number that
//! does not parse raises (no silent default).

use super::error::{Error, Result};
use super::reader::{Attr, Attrs};

const MAX_DEPTH: usize = 256;

/// `(path, text, encoding ordinal)` of every element holding only text, in document order.
pub(super) type Leaf = (String, String, usize);

fn bad(msg: &str) -> Error {
    Error::Value(format!("ISMRMRD XML header: {msg}"))
}

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

pub(super) fn leaves(xml: &str) -> Result<Vec<Leaf>> {
    let mut out = Vec::new();
    let mut stack: Vec<&str> = Vec::new();
    let (mut text, mut leaf, mut enc, mut i) = (String::new(), false, 0usize, 0usize);
    let skip = |from: usize, end: &str| {
        xml[from..]
            .find(end)
            .map(|k| from + k + end.len())
            .ok_or_else(|| bad(&format!("unterminated construct, expected '{end}'")))
    };
    while let Some(rel) = xml[i..].find('<') {
        let lt = i + rel;
        text.push_str(&xml[i..lt]);
        let rest = &xml[lt..];
        if rest.starts_with("<!--") {
            i = skip(lt, "-->")?;
            continue;
        }
        if let Some(body) = rest.strip_prefix("<![CDATA[") {
            let end = body.find("]]>").ok_or_else(|| bad("unterminated CDATA"))?;
            text.push_str(&body[..end]);
            i = lt + 9 + end + 3;
            continue;
        }
        if rest.starts_with("<?") || rest.starts_with("<!") {
            i = skip(lt, ">")?;
            continue;
        }
        let gt = skip(lt, ">")?;
        let tag = xml[lt + 1..gt - 1].trim();
        i = gt;
        if let Some(name) = tag.strip_prefix('/') {
            let name = local(name.trim());
            if stack.pop() != Some(name) {
                return Err(bad(&format!("closing tag </{name}> does not match")));
            }
            if leaf {
                let mut path = stack.join("/");
                path.push('/');
                path.push_str(name);
                out.push((path, unescape(text.trim()), enc));
            }
            leaf = false;
            text.clear();
            continue;
        }
        let closed = tag.ends_with('/');
        let name = local(
            tag.trim_end_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or(""),
        );
        if name.is_empty() {
            return Err(bad("empty tag"));
        }
        if stack.len() == 1 && name == "encoding" {
            enc += 1;
        }
        text.clear();
        leaf = !closed;
        if !closed {
            if stack.len() >= MAX_DEPTH {
                return Err(bad("nesting deeper than 256"));
            }
            stack.push(name);
        }
    }
    if !stack.is_empty() {
        return Err(bad(&format!("unclosed element <{}>", stack.join("/"))));
    }
    Ok(out)
}

pub(super) struct Header {
    leaves: Vec<Leaf>,
    /// 1-based ordinal of the `<encoding>` the acquisitions reference.
    enc: usize,
}

impl Header {
    fn all(&self, path: &str, in_enc: bool) -> impl Iterator<Item = &str> {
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

/// The header scalars, for the encoding numbered `encoding_space_ref` (0-based, as in the
/// acquisition header).
pub fn header_attrs(xml: &str, encoding_space_ref: usize) -> Result<Attrs> {
    let leaves = leaves(xml)?;
    if !leaves
        .iter()
        .any(|(p, _, _)| p.starts_with("ismrmrdHeader/"))
    {
        return Err(bad("the root element is not <ismrmrdHeader>"));
    }
    let n_enc = leaves.iter().map(|l| l.2).max().unwrap_or(0);
    if encoding_space_ref >= n_enc {
        return Err(bad(&format!(
            "acquisitions reference encoding {encoding_space_ref}; the header has {n_enc}"
        )));
    }
    let h = Header {
        leaves,
        enc: encoding_space_ref + 1,
    };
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
