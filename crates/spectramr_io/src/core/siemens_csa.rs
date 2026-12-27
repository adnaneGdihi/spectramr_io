//! Values of a Siemens CSA2 header, the private element (0029,xx10) "CSA Image Header Info" of
//! classic Siemens MR files. The layout is the one nibabel documents ("Siemens format DICOM with
//! CSA header"): `SV10`, four bytes, the tag count, a check word; per tag a 64-byte name, VM, VR,
//! SyngoDT, item count and a check word; per item four words (the second is its length) and the
//! text, padded to four bytes. The older CSA1 layout (no `SV10`) is not read.

fn word(b: &[u8], at: usize) -> Option<usize> {
    let w = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize)
}

fn text(b: &[u8]) -> &str {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    std::str::from_utf8(&b[..end]).unwrap_or("").trim()
}

/// The non-empty items of tag `name` as numbers; `None` when the header, the tag or a number does
/// not parse. Every step moves forward inside `b`, so a corrupt count ends at its last byte.
pub fn numbers(b: &[u8], name: &str) -> Option<Vec<f64>> {
    if !b.starts_with(b"SV10") {
        return None;
    }
    let tags = word(b, 8)?;
    let mut at = 16;
    for _ in 0..tags {
        let this = text(b.get(at..at + 64)?) == name;
        let items = word(b, at + 76)?;
        at += 84;
        let mut out = Vec::new();
        for _ in 0..items {
            let len = word(b, at + 4)?;
            at += 16;
            let item = text(b.get(at..at.checked_add(len)?)?);
            if this && !item.is_empty() {
                out.push(item.parse().ok()?);
            }
            at = at.checked_add(len.next_multiple_of(4))?;
        }
        if this {
            return Some(out);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::numbers;

    /// A CSA2 header of `(name, items)` tags.
    pub fn csa(tags: &[(&str, &[&str])]) -> Vec<u8> {
        let mut b = b"SV10\x04\x03\x02\x01".to_vec();
        b.extend((tags.len() as u32).to_le_bytes());
        b.extend(77u32.to_le_bytes());
        for (name, items) in tags {
            let mut n = name.as_bytes().to_vec();
            n.resize(64, 0);
            b.extend(n);
            b.extend(1u32.to_le_bytes());
            b.extend(b"FD\0\0");
            b.extend(4u32.to_le_bytes());
            b.extend((items.len() as u32).to_le_bytes());
            b.extend(77u32.to_le_bytes());
            for i in *items {
                let len = i.len() as u32;
                [len, len, 77, len]
                    .iter()
                    .for_each(|w| b.extend(w.to_le_bytes()));
                b.extend(i.as_bytes());
                b.resize(b.len().next_multiple_of(4), 0);
            }
        }
        b
    }

    #[test]
    fn values_come_back_and_every_truncation_ends() {
        let b = csa(&[
            ("Echo", &["1"]),
            ("SliceNormalVector", &["0.5", "-0.25 ", "", "1"]),
        ]);
        assert_eq!(
            numbers(&b, "SliceNormalVector"),
            Some(vec![0.5, -0.25, 1.0])
        );
        assert_eq!(numbers(&b, "Missing"), None);
        assert_eq!(numbers(&b[4..], "Echo"), None);
        for n in 0..b.len() - 1 {
            assert_eq!(numbers(&b[..n], "Missing"), None, "{n}");
        }
        let mut huge = b.clone();
        huge[8..12].fill(0xFF);
        huge[16 + 76..16 + 80].fill(0xFF);
        assert_eq!(numbers(&huge, "Missing"), None);
    }
}
