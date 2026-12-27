//! The Philips `.list` text file: general information and the index of the sample vectors of its `.data` file.
//!
//! Lines beginning with `#` are comments; the one naming the columns (`# typ mix dyn ... size
//! offset`) defines the table. Lines beginning with `.` hold general information (`.  mix echo n.a. name : values`). Every
//! other line is one vector: its type (STD, NOI, PHX, ...), its labels, and its size and offset in
//! bytes. Imaging exports label `ky kz n.a.` and spectroscopic ones `kx ky kz`, so columns are found
//! by name.
//!
//! Consecutive vectors that differ only in the channel are one line. All lines of a type must
//! hold the same channels in the same order; a missing one is refused, never filled: scanner
//! release 12 and later is known to drop rows, after which the offsets are wrong too
//! (PhilipsDataList.jl, MIT, whose description of the format this follows).
//!
//! Memory: 8 bytes per vector and 80 per line of the wanted type, less than their text.

use super::error::{Error, Result};
use std::io::{BufRead, BufReader, Read};

/// Longest line accepted; a real one is about 150 bytes.
const LINE_MAX: u64 = 4096;
/// Most general-information lines kept; a real file has about 30.
const INFO_MAX: usize = 4096;

/// The per-line labels, as the file names them.
pub const LABELS: [&str; 17] = [
    "mix", "dyn", "card", "echo", "loca", "extr1", "extr2", "kx", "ky", "kz", "aver", "sign", "rf",
    "grad", "enc", "rtop", "rr",
];

/// One general-information line: its three leading indices, its name and its value text.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub index: [i64; 3],
    pub name: String,
    pub value: String,
}

#[derive(Debug, Default)]
pub struct Index {
    pub info: Vec<Info>,
    /// Vector counts by type, in order of appearance.
    pub types: Vec<(String, u64)>,
    /// Which of [`LABELS`] the file has.
    pub present: [bool; LABELS.len()],
    pub channels: Vec<i32>,
    /// Bytes of every vector of the wanted type.
    pub bytes: u64,
    /// One label row per line.
    pub labels: Vec<[i32; LABELS.len()]>,
    /// `[line, channel]` byte offsets.
    pub offsets: Vec<u64>,
}

struct Columns {
    count: usize,
    /// Column of `chan`, `size`, `offset`.
    at: [usize; 3],
    labels: [Option<usize>; LABELS.len()],
}

fn columns(line: &str) -> Result<Option<Columns>> {
    let names: Vec<&str> = line.trim_start_matches('#').split_whitespace().collect();
    if names.first() != Some(&"typ") {
        return Ok(None);
    }
    // The legend above the table also starts a line with "typ".
    if !names.contains(&"offset") || !names.contains(&"chan") {
        return Ok(None);
    }
    let find = |n: &str| names.iter().position(|m| *m == n);
    let need = |n: &str| {
        find(n).ok_or_else(|| Error::Value(format!("the .list table has no column {n:?}")))
    };
    Ok(Some(Columns {
        count: names.len(),
        at: [need("chan")?, need("size")?, need("offset")?],
        labels: LABELS.map(find),
    }))
}

fn info(line: &str) -> Option<Info> {
    let (head, value) = line.trim_start_matches('.').split_once(':')?;
    let mut words = head.split_whitespace();
    let mut next = || words.next()?.parse().ok();
    let index = [next()?, next()?, next()?];
    let name = words.collect::<Vec<_>>().join(" ");
    Some(Info {
        index,
        name,
        value: value.trim().to_owned(),
    })
}

/// The index of the vectors of type `wanted`.
pub fn read(file: impl Read, wanted: &str) -> Result<Index> {
    let mut file = BufReader::with_capacity(1 << 16, file);
    let mut out = Index::default();
    let mut table: Option<Columns> = None;
    let mut line = Vec::new();
    let mut open: Vec<i32> = Vec::new();
    for number in 1u64.. {
        line.clear();
        if (&mut file).take(LINE_MAX).read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if line.len() as u64 == LINE_MAX {
            return Err(Error::Value(format!(
                ".list line {number} is longer than {LINE_MAX} bytes"
            )));
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        match text.as_bytes().first() {
            None => continue,
            Some(b'#') => {
                if table.is_none() {
                    table = columns(text)?;
                }
                continue;
            }
            Some(b'.') => {
                if out.info.len() < INFO_MAX {
                    out.info.extend(info(text));
                }
                continue;
            }
            Some(_) => {}
        }
        let cols = table.as_ref().ok_or_else(|| {
            Error::Value(format!(
                ".list line {number} comes before the line naming the columns (# typ mix ...)"
            ))
        })?;
        let fields: Vec<&str> = text.split_whitespace().collect();
        let bad = |what: &str| Error::Value(format!(".list line {number}: {what}"));
        if fields.len() != cols.count {
            return Err(bad(&format!(
                "{} fields, but the table has {} columns",
                fields.len(),
                cols.count
            )));
        }
        let kind = fields[0];
        match out.types.iter().position(|t| t.0 == kind) {
            Some(k) => out.types[k].1 += 1,
            None if out.types.len() < 64 && kind.len() <= 16 => {
                out.types.push((kind.to_owned(), 1));
            }
            None => return Err(bad("no vector type")),
        }
        if kind != wanted {
            continue;
        }
        let mut row = [0i32; LABELS.len()];
        for (v, c) in row.iter_mut().zip(cols.labels) {
            if let Some(c) = c {
                *v = label(fields[c]).ok_or_else(|| bad(&format!("label {:?}", fields[c])))?;
            }
        }
        let [chan, size, offset] = cols.at.map(|c| fields[c]);
        let chan: i32 = chan.parse().map_err(|_| bad("no channel number"))?;
        let size: u64 = size.parse().map_err(|_| bad("no vector size"))?;
        let offset: u64 = offset.parse().map_err(|_| bad("no vector offset"))?;
        if out.offsets.is_empty() {
            out.bytes = size;
            out.present = cols.labels.map(|c| c.is_some());
        } else if size != out.bytes {
            return Err(Error::Unsupported(format!(
                "ragged {wanted} vectors: .list line {number} has {size} bytes, the first one {}",
                out.bytes
            )));
        }
        let same = out.labels.last() == Some(&row) && !open.contains(&chan);
        if !same {
            close(&mut out, &mut open, wanted)?;
            out.labels.push(row);
        }
        open.push(chan);
        out.offsets.push(offset);
    }
    close(&mut out, &mut open, wanted)?;
    if out.labels.is_empty() {
        let found: Vec<&str> = out.types.iter().map(|t| t.0.as_str()).collect();
        return Err(Error::Key(format!(
            "no vectors of type {wanted:?} in the .list file; it has {found:?}"
        )));
    }
    Ok(out)
}

/// A label as a whole number; `rtop` and `rr` may be written with decimals.
fn label(t: &str) -> Option<i32> {
    t.parse().ok().or_else(|| {
        let v: f64 = t.parse().ok()?;
        (v.abs() < 2e9).then(|| v.round() as i32)
    })
}

/// Checks that the line just read holds the channels of the first one.
fn close(out: &mut Index, open: &mut Vec<i32>, wanted: &str) -> Result<()> {
    if open.is_empty() {
        return Ok(());
    }
    if out.labels.len() == 1 {
        out.channels = std::mem::take(open);
    } else if *open != out.channels {
        return Err(Error::Unsupported(format!(
            "ragged {wanted} lines: line {} of the .list file holds channels {open:?}, the first one \
             {:?} (rows dropped by the exporter shift the offsets of all later ones)",
            out.labels.len() - 1,
            out.channels
        )));
    }
    open.clear();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = ".    0    0    0  number of coil channels            :    2\n\
.    0    0    0  kx_range                           :  -4   3\n\
# typ = type of the vector\n\
# typ mix   dyn   card  echo  loca  chan  extr1 extr2 ky    kz    n.a.  aver  sign  rf    grad  enc   rtop  rr    size   offset\n";

    fn row(typ: &str, chan: i32, ky: i32, size: u64, offset: u64) -> String {
        format!("  {typ} 0 0 0 0 0 {chan} 0 0 {ky} 0 0 0 1 0 0 0 0 0 {size} {offset}\n")
    }

    #[test]
    fn groups_channels_into_lines() {
        let text = [
            HEAD.to_owned(),
            row("NOI", 0, 0, 32, 0),
            row("STD", 0, -4, 64, 32),
            row("STD", 3, -4, 64, 96),
            row("STD", 0, 5, 64, 160),
            row("STD", 3, 5, 64, 224),
        ]
        .concat();
        let i = read(text.as_bytes(), "STD").unwrap();
        assert_eq!((i.channels.as_slice(), i.bytes), (&[0, 3][..], 64));
        assert_eq!(i.offsets, [32, 96, 160, 224]);
        assert_eq!([i.labels[0][8], i.labels[1][8]], [-4, 5]);
        assert_eq!(i.types, [("NOI".to_owned(), 1), ("STD".to_owned(), 4)]);
        assert_eq!(i.info[1].name, "kx_range");
        assert_eq!(i.info[1].value, "-4   3");
        assert!(!i.present[7] && i.present[8]);
    }

    #[test]
    fn a_repeated_channel_starts_a_new_line() {
        let rows: String = (0..4)
            .map(|k| row("STD", k % 2, 1, 8, 8 * k as u64))
            .collect();
        let i = read((HEAD.to_owned() + &rows).as_bytes(), "STD").unwrap();
        assert_eq!(i.labels.len(), 2);
    }

    #[test]
    fn a_dropped_row_is_refused() {
        let text = [
            HEAD.to_owned(),
            row("STD", 0, 1, 8, 0),
            row("STD", 1, 1, 8, 8),
            row("STD", 0, 2, 8, 16),
        ]
        .concat();
        let e = read(text.as_bytes(), "STD").unwrap_err();
        assert!(
            matches!(&e, Error::Unsupported(m) if m.contains("line 1")),
            "{e}"
        );
    }

    #[test]
    fn malformed_lines_raise() {
        for text in [
            row("STD", 0, 1, 8, 0),
            HEAD.to_owned() + "STD 0 0\n",
            HEAD.to_owned() + &row("STD", 0, 1, 8, 0).replace(" 8 0\n", " -8 0\n"),
            HEAD.to_owned()
                + &row("STD", 0, 1, 8, 0).replace(" 8 0\n", " 8 99999999999999999999\n"),
            HEAD.to_owned() + &" ".repeat(5000),
            HEAD.to_owned(),
        ] {
            assert!(read(text.as_bytes(), "STD").is_err(), "{text}");
        }
    }
}
