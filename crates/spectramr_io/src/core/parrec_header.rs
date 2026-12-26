//! The Philips `.par` text header (export tool versions 4, 4.1 and 4.2): the general information
//! as `name : value`, and one row of numbers per image of the `.rec` file. The columns are fixed
//! by the version, whose own comment block names them; a row with another number of fields raises. The row
//! layout follows nibabel's `parrec.py` (MIT), which the tests compare against on real headers.

use super::error::{Error, Result};
use super::staged;
use std::collections::HashSet;
use std::io::Read;
use std::path::Path;

/// Largest header accepted; a real one is a few megabytes at most.
const MAX_FILE: u64 = 256 << 20;

/// One image. Angles and positions are in the header's order: AP, FH, RL.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub slice: i64,
    pub echo: i64,
    pub dynamic: i64,
    pub phase: i64,
    /// 0 magnitude, 1 real, 2 imaginary, 3 phase.
    pub kind: i64,
    pub sequence: i64,
    pub index: i64,
    pub bits: i64,
    pub size: [i64; 2],
    pub rescale: (f64, f64),
    pub scale_slope: f64,
    pub thickness_gap: [f64; 2],
    /// 1 transverse, 2 sagittal, 3 coronal.
    pub orientation: i64,
    pub spacing: [f64; 2],
    pub echo_time: f64,
    pub b_value: f64,
    pub flip: f64,
    pub b_number: i64,
    pub gradient_number: i64,
    pub gradient: [f64; 3],
    pub label: i64,
}

impl Image {
    /// What tells two images of one slice apart.
    pub fn volume_key(&self) -> [i64; 8] {
        [
            self.echo,
            self.dynamic,
            self.phase,
            self.kind,
            self.sequence,
            self.b_number,
            self.gradient_number,
            self.label,
        ]
    }
}

pub struct Par {
    pub text: String,
    pub version: String,
    general: Vec<(String, String)>,
    pub images: Vec<Image>,
}

fn fields(version: &str) -> Option<usize> {
    match version {
        "V4" => Some(41),
        "V4.1" => Some(48),
        "V4.2" => Some(49),
        _ => None,
    }
}

fn image(line: &str, count: usize) -> Result<Image> {
    let f: Vec<&str> = line.split_whitespace().collect();
    if f.len() != count {
        return Err(Error::Value(format!(
            "a .par image row has {} fields, this version has {count}",
            f.len()
        )));
    }
    let bad = |k: usize| Error::Value(format!(".par image row field {}: {:?}", k + 1, f[k]));
    let int = |k: usize| f[k].parse::<i64>().map_err(|_| bad(k));
    let num = |k: usize| f[k].parse::<f64>().map_err(|_| bad(k));
    let (v41, v42) = (count >= 48, count >= 49);
    Ok(Image {
        slice: int(0)?,
        echo: int(1)?,
        dynamic: int(2)?,
        phase: int(3)?,
        kind: int(4)?,
        sequence: int(5)?,
        index: int(6)?,
        bits: int(7)?,
        size: [int(9)?, int(10)?],
        rescale: (num(12)?, num(11)?),
        scale_slope: num(13)?,
        thickness_gap: [num(22)?, num(23)?],
        orientation: int(25)?,
        spacing: [num(28)?, num(29)?],
        echo_time: num(30)?,
        b_value: num(33)?,
        flip: num(35)?,
        b_number: if v41 { int(41)? } else { 1 },
        gradient_number: if v41 { int(42)? } else { 1 },
        gradient: if v41 {
            [num(45)?, num(46)?, num(47)?]
        } else {
            [0.0; 3]
        },
        label: if v42 { int(48)? } else { 1 },
    })
}

impl Par {
    pub fn read(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        staged::open(path)?
            .take(MAX_FILE + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE {
            return Err(Error::Value(format!(
                "the .par file is larger than {MAX_FILE} bytes"
            )));
        }
        Self::parse(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn parse(text: String) -> Result<Self> {
        let version = text
            .lines()
            .take_while(|l| l.trim_start().starts_with('#') || l.trim().is_empty())
            .find(|l| l.contains("image export tool"))
            .and_then(|l| l.split_whitespace().last())
            .ok_or_else(|| {
                Error::Value("not a .par file: no \"image export tool\" version line".into())
            })?
            .to_owned();
        let count = fields(&version).ok_or_else(|| {
            Error::Unsupported(format!(
                ".par version {version:?} (V4, V4.1 and V4.2 are read)"
            ))
        })?;
        let (mut general, mut images) = (Vec::new(), Vec::new());
        for line in text.lines().map(str::trim) {
            match line.as_bytes().first() {
                None | Some(b'#') => {}
                Some(b'.') => {
                    if let Some((k, v)) = line[1..].split_once(':') {
                        let k: Vec<&str> = k.split_whitespace().collect();
                        general.push((k.join(" "), v.trim().to_owned()));
                    }
                }
                Some(_) => images.push(image(line, count)?),
            }
        }
        if images.is_empty() {
            return Err(Error::Value("the .par file lists no image".into()));
        }
        Ok(Par {
            text,
            version,
            general,
            images,
        })
    }

    /// The general information whose name starts with `name` (any case): exports of one version spell the
    /// unit differently.
    pub fn general(&self, name: &str) -> Option<&str> {
        self.general
            .iter()
            .find(|(k, _)| {
                k.get(..name.len())
                    .is_some_and(|k| k.eq_ignore_ascii_case(name))
            })
            .map(|(_, v)| v.as_str())
            .filter(|v| !v.is_empty())
    }

    pub fn numbers(&self, name: &str) -> Option<Vec<f64>> {
        self.general(name)?
            .split_whitespace()
            .map(|t| t.parse().ok())
            .collect()
    }

    /// Raises when the images hold other numbers of slices, echoes or dynamics than announced.
    pub fn check_whole(&self) -> Result<()> {
        for (k, name) in ["slices", "echoes", "dynamics"].into_iter().enumerate() {
            let labels = self.images.iter().map(|i| [i.slice, i.echo, i.dynamic][k]);
            let have: HashSet<i64> = labels.collect();
            let announced = self.numbers(&format!("Max. number of {name}"));
            let announced = announced.and_then(|v| v.first().copied());
            if let Some(n) = announced.filter(|&n| n != have.len() as f64) {
                return Err(Error::Value(format!(
                    "the .par file lists {} {name} but announces {n} (aborted scan or export?); \
                     permit_truncated=True reads the whole volumes it lists",
                    have.len()
                )));
            }
        }
        Ok(())
    }

    pub fn three(&self, name: &str) -> Option<[f64; 3]> {
        self.numbers(name)?.try_into().ok()
    }
}
