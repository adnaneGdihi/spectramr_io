//! The ISMRMRD XML header as one dict for a caller that holds only the text: the scalars the
//! reader attaches (`ismrmrd_xml::scalars`) plus the vendor, receiver channels, slice geometry,
//! echo train, sequence name, averages and receiver bandwidth. Tags match by local name, so a
//! prefixed (`ns0:`), default-namespace or bare header reads alike. An element absent from the
//! header is `None`; malformed XML or a present value that does not parse raises.

use super::error::{Error, Result};
use super::ismrmrd_xml::{Header, check_root, leaves, n_encodings, scalars};
use super::reader::{Attr, Attrs};

/// `(key, local tags)` of the numeric tags found at any depth, as the M4Raw header writes them
/// (`sliceThickness` sits under `encoding`, not in the schema). A later tag overrides an earlier.
const NUMERIC_ANYWHERE: [(&str, &[&str]); 3] = [
    ("slice_thickness_mm", &["sliceThickness"]),
    ("slice_spacing_mm", &["spacingBetweenSlices"]),
    (
        "echo_train_length",
        &["echo_train_length", "echoTrainLength"],
    ),
];
/// Free text, kept verbatim (`echo_spacing` is `16.3ms` or `N/A` on M4Raw).
const TEXT_ANYWHERE: [(&str, &str); 3] = [
    ("echo_spacing", "echo_spacing"),
    ("sequence_type", "sequence_type"),
    ("protocol_name", "protocolName"),
];
const BANDWIDTH_NAMES: [&str; 3] = ["bandwidth_hz_px", "pixelbandwidth", "bandwidthperpixel"];

fn bad(msg: &str) -> Error {
    Error::Value(format!("ISMRMRD XML header: {msg}"))
}

fn tag_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn first_anywhere<'a>(h: &'a Header, tag: &str) -> Option<(&'a str, &'a str)> {
    h.leaves
        .iter()
        .find(|(p, _, _)| tag_of(p) == tag)
        .map(|(p, t, _)| (p.as_str(), t.as_str()))
}

fn text_at(h: &Header, path: &str) -> Attr {
    match h.all(path, false).next() {
        Some(t) if !t.is_empty() => Attr::from(t),
        _ => Attr::None,
    }
}

fn number_at(h: &Header, path: &str, int: bool) -> Result<Attr> {
    match h.all(path, false).next() {
        None => Ok(Attr::None),
        Some(t) if int => Header::num(path, t).map(Attr::Int),
        Some(t) => Header::num(path, t).map(Attr::Float),
    }
}

/// The receiver bandwidth of `userParameters/userParameterDouble|Long`, the last one named
/// `bandwidth_hz_px`, `PixelBandwidth` or `BandwidthPerPixel` (any case). A parameter with a
/// name and no value, or a value and no name, raises.
fn bandwidth(h: &Header) -> Result<Attr> {
    let mut found = Attr::None;
    for tag in ["userParameterDouble", "userParameterLong"] {
        let prefix = format!("ismrmrdHeader/userParameters/{tag}/");
        let mut name: Option<&str> = None;
        for (p, t, _) in h.leaves.iter().filter(|l| l.0.starts_with(&prefix)) {
            match &p[prefix.len()..] {
                "name" => {
                    if let Some(prev) = name.replace(t.as_str()) {
                        return Err(bad(&format!("a {tag} named {prev:?} has no value")));
                    }
                }
                "value" => {
                    let Some(n) = name.take() else {
                        return Err(bad(&format!("a {tag} value {t:?} has no name")));
                    };
                    if BANDWIDTH_NAMES.contains(&n.to_lowercase().as_str()) {
                        found = Attr::Float(Header::num(p, t)?);
                    }
                }
                _ => {}
            }
        }
        if let Some(n) = name {
            return Err(bad(&format!("a {tag} named {n:?} has no value")));
        }
    }
    Ok(found)
}

/// [`scalars`] of the encoding numbered `encoding` (0-based) plus the extra fields; a header with
/// no `<encoding>` yields `None` for the encoding-scoped ones, and an `encoding` past the last
/// one raises.
pub fn header_fields(xml: &str, encoding: usize) -> Result<Attrs> {
    let leaves = leaves(xml)?;
    check_root(&leaves)?;
    let n_enc = n_encodings(&leaves);
    if encoding > 0 && encoding >= n_enc {
        return Err(bad(&format!(
            "encoding {encoding} requested; the header has {n_enc}"
        )));
    }
    let h = Header {
        leaves,
        enc: encoding + 1,
    };
    let mut out = scalars(&h, n_enc)?;
    out.push((
        "system_vendor".into(),
        text_at(&h, "acquisitionSystemInformation/systemVendor"),
    ));
    out.push((
        "receiver_channels".into(),
        number_at(&h, "acquisitionSystemInformation/receiverChannels", true)?,
    ));
    out.push((
        "averages".into(),
        number_at(&h, "sequenceParameters/averages", false)?,
    ));
    out.push(("bandwidth_hz_px".into(), bandwidth(&h)?));
    for (key, tag) in TEXT_ANYWHERE {
        let v = match first_anywhere(&h, tag) {
            Some((_, t)) if !t.is_empty() => Attr::from(t),
            _ => Attr::None,
        };
        out.push((key.into(), v));
    }
    for (key, tags) in NUMERIC_ANYWHERE {
        let mut v = Attr::None;
        for tag in tags {
            if let Some((p, t)) = first_anywhere(&h, tag) {
                v = Attr::Float(Header::num(p, t)?);
            }
        }
        out.push((key.into(), v));
    }
    Ok(out)
}

#[cfg(test)]
#[path = "tests_ismrmrd_header.rs"]
mod tests;
