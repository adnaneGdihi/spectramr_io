//! The reader: version, definitions, signature, event tables and the checks that need them all.

use super::events::{self, Adc, Block, Grad, Rf};
use super::ext::{Extensions, SUPPORTED};
use super::lines::{Line, bad, sections};
use super::md5::md5_hex;
use super::shapes;
use crate::core::error::{Error, Result};
use crate::core::sha256::sha256_hex;
use std::collections::{BTreeMap, HashMap};

const RASTERS: [&str; 4] = [
    "AdcRasterTime",
    "BlockDurationRaster",
    "GradientRasterTime",
    "RadiofrequencyRasterTime",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signature {
    Verified,
    Absent,
}

impl Signature {
    pub fn name(self) -> &'static str {
        match self {
            Signature::Verified => "verified",
            Signature::Absent => "absent",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sequence {
    pub version: (u64, u64, u64),
    pub definitions: BTreeMap<String, String>,
    pub signature: Signature,
    /// MD5 of the signed part (the whole file when unsigned).
    pub md5: String,
    pub block_raster: f64,
    pub grad_raster: f64,
    pub rf_raster: f64,
    pub blocks: Vec<Block>,
    pub rf: HashMap<u64, Rf>,
    pub grad: HashMap<u64, Grad>,
    pub adc: HashMap<u64, Adc>,
    pub shapes: HashMap<u64, Vec<f64>>,
    pub(super) ext: Extensions,
    /// What is transverse when an excitation starts is taken as gone. A property of the
    /// simulation, which no file states.
    pub ideal_spoiling: bool,
}

impl Sequence {
    pub fn duration_units(&self) -> u64 {
        self.blocks.iter().map(|b| b.units).sum()
    }

    pub fn duration_s(&self) -> f64 {
        self.duration_units() as f64 * self.block_raster
    }
}

/// The text before `[SIGNATURE]` and, when the section exists, whether its hash matches.
fn signature(text: &str) -> Result<(&str, Option<(String, String)>)> {
    let Some(at) = text
        .match_indices("[SIGNATURE]")
        .map(|(i, _)| i)
        .find(|&i| i > 0 && text.as_bytes()[i - 1] == b'\n')
    else {
        return Ok((text, None));
    };
    let body = &text[..at - 1];
    let mut fields = HashMap::new();
    for l in text[at..].lines().skip(1) {
        let l = l.trim();
        if let Some((k, v)) = l.split_once(char::is_whitespace)
            && !l.starts_with('#')
        {
            fields.insert(k.to_owned(), v.trim().to_owned());
        }
    }
    match (fields.remove("Type"), fields.remove("Hash")) {
        (Some(t), Some(h)) => Ok((body, Some((t, h)))),
        _ => Err(Error::Value("pulseq [SIGNATURE] lacks Type or Hash".into())),
    }
}

/// Read a text `.seq` file (versions 1.4.x and 1.5.x).
pub fn read(bytes: &[u8]) -> Result<Sequence> {
    if bytes.starts_with(b"\x01pulseq") || bytes.contains(&0) {
        return Err(Error::Unsupported(
            "binary pulseq files are not supported; pass a text .seq".into(),
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| Error::Value(format!("pulseq file is not UTF-8 text: {e}")))?;
    let (body, sig) = signature(text)?;
    let (signature, md5) = match sig {
        None => (Signature::Absent, md5_hex(bytes)),
        Some((ty, hash)) => {
            let got = match ty.as_str() {
                "md5" => md5_hex(body.as_bytes()),
                "sha256" => sha256_hex(body.as_bytes()),
                other => {
                    return Err(Error::Unsupported(format!(
                        "pulseq signature type {other:?} is not supported (md5, sha256)"
                    )));
                }
            };
            if !got.eq_ignore_ascii_case(&hash) {
                return Err(Error::Value(format!(
                    "pulseq signature does not match: file says {hash}, content hashes to {got}"
                )));
            }
            (Signature::Verified, md5_hex(body.as_bytes()))
        }
    };

    let secs = sections(body)?;
    let sec = |name: &str| -> &[Line<'_>] {
        secs.iter()
            .find(|(n, _)| *n == name)
            .map_or(&[], |(_, l)| l.as_slice())
    };
    let version = version(sec("VERSION"))?;
    let v15 = version.1 == 5;
    let mut definitions = BTreeMap::new();
    for l in sec("DEFINITIONS") {
        let (k, v) = l
            .text
            .split_once(char::is_whitespace)
            .unwrap_or((l.text, ""));
        definitions.insert(k.to_owned(), v.trim().to_owned());
    }
    if let Some(req) = definitions.get("RequiredExtensions")
        && let Some(x) = req.split_whitespace().find(|x| !SUPPORTED.contains(x))
    {
        return Err(Error::Unsupported(format!(
            "pulseq RequiredExtensions lists {x}, which is not supported"
        )));
    }
    let raster = |name: &str| -> Result<f64> {
        definitions
            .get(name)
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                Error::Value(format!(
                    "pulseq file lacks the required positive definition {name}"
                ))
            })
    };
    for name in RASTERS {
        raster(name)?;
    }
    let mut grad = HashMap::new();
    events::traps(sec("TRAP"), &mut grad)?;
    events::arbs(sec("GRADIENTS"), v15, &mut grad)?;
    let seq = Sequence {
        version,
        signature,
        md5,
        block_raster: raster("BlockDurationRaster")?,
        grad_raster: raster("GradientRasterTime")?,
        rf_raster: raster("RadiofrequencyRasterTime")?,
        definitions,
        blocks: events::blocks(sec("BLOCKS"))?,
        rf: events::rf(sec("RF"), v15)?,
        grad,
        adc: events::adc(sec("ADC"), v15)?,
        shapes: shapes::parse(sec("SHAPES"))?,
        ext: Extensions::parse(sec("EXTENSIONS"))?,
        ideal_spoiling: false,
    };
    if seq.blocks.is_empty() {
        return Err(Error::Value("pulseq file declares no blocks".into()));
    }
    check_references(&seq)?;
    Ok(seq)
}

fn version(lines: &[Line<'_>]) -> Result<(u64, u64, u64)> {
    let mut v = [None; 3];
    for l in lines {
        let f = l.exactly(2, "a version field")?;
        let i = ["major", "minor", "revision"]
            .iter()
            .position(|k| *k == f[0])
            .ok_or_else(|| l.err(format!("unknown version field {:?}", f[0])))?;
        // Revisions such as "0post1" keep their leading digits.
        let digits: String = f[1].chars().take_while(char::is_ascii_digit).collect();
        v[i] = Some(l.int(&digits)?);
    }
    let [Some(a), Some(b), Some(c)] = v else {
        return Err(Error::Value("pulseq file lacks a full [VERSION]".into()));
    };
    if a != 1 || !(4..=5).contains(&b) {
        return Err(Error::Unsupported(format!(
            "pulseq version {a}.{b}.{c} is not supported (1.4.x and 1.5.x)"
        )));
    }
    Ok((a, b, c))
}

/// Every id a block or event names exists, and shapes of an RF pulse agree in length.
fn check_references(s: &Sequence) -> Result<()> {
    for b in &s.blocks {
        let gone = |what: &str, id: u64| {
            bad(
                b.line,
                format!("block {} names {what} {id}, which is not defined", b.id),
            )
        };
        if b.rf != 0 && !s.rf.contains_key(&b.rf) {
            return Err(gone("RF event", b.rf));
        }
        if b.adc != 0 && !s.adc.contains_key(&b.adc) {
            return Err(gone("ADC event", b.adc));
        }
        if let Some(&g) = b.grad.iter().find(|&&g| g != 0 && !s.grad.contains_key(&g)) {
            return Err(gone("gradient", g));
        }
    }
    let shape = |line: usize, id: u64| {
        s.shapes
            .get(&id)
            .ok_or_else(|| bad(line, format!("shape {id} is not defined")))
    };
    for r in s.rf.values() {
        let n = shape(r.line, r.mag)?.len();
        for id in [r.phase, r.time].into_iter().filter(|&id| id != 0) {
            if shape(r.line, id)?.len() != n {
                return Err(bad(
                    r.line,
                    format!("RF shape {id} length differs from its magnitude"),
                ));
            }
        }
    }
    for g in s.grad.values() {
        if let Grad::Arb {
            shape: id,
            time,
            line,
            ..
        } = *g
        {
            let n = shape(line, id)?.len();
            if time > 0 && shape(line, time as u64)?.len() != n {
                return Err(bad(
                    line,
                    "gradient time shape length differs from its amplitude",
                ));
            }
        }
    }
    Ok(())
}
