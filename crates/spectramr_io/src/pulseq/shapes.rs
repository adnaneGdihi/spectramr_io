//! `[SHAPES]`: run-length coding on the derivative (two equal values are followed by the number of
//! further repeats); a shape whose value count equals `num_samples` is stored uncompressed.

use super::lines::Line;
use crate::core::error::Result;
use std::collections::HashMap;

/// Largest shape the reader expands (guards a crafted repeat count).
const MAX_SAMPLES: u64 = 1 << 24;

pub(super) fn parse(lines: &[Line<'_>]) -> Result<HashMap<u64, Vec<f64>>> {
    let mut out = HashMap::new();
    let mut i = 0;
    while i < lines.len() {
        let head = lines[i];
        let f = head.exactly(2, "a shape header")?;
        if f[0] != "shape_id" {
            return Err(head.err("expected 'shape_id <id>'"));
        }
        let id = head.int(f[1])?;
        let count = lines
            .get(i + 1)
            .ok_or_else(|| head.err("shape without num_samples"))?;
        let f = count.exactly(2, "num_samples")?;
        if f[0] != "num_samples" {
            return Err(count.err("expected 'num_samples <n>'"));
        }
        let n = count.int(f[1])?;
        if n == 0 || n > MAX_SAMPLES {
            return Err(count.err(format!("shape {id}: num_samples {n} is out of range")));
        }
        let mut data = Vec::new();
        i += 2;
        while i < lines.len() && !lines[i].text.starts_with("shape_id") {
            let v = lines[i].exactly(1, "a shape sample")?;
            data.push(lines[i].num(v[0])?);
            i += 1;
        }
        let full = expand(&data, n as usize).ok_or_else(|| {
            head.err(format!("shape {id} does not decompress to num_samples {n}"))
        })?;
        if out.insert(id, full).is_some() {
            return Err(head.err(format!("shape {id} is defined twice")));
        }
    }
    Ok(out)
}

/// The `n` samples of `data`, or `None` when the lengths disagree.
pub(super) fn expand(data: &[f64], n: usize) -> Option<Vec<f64>> {
    if data.len() == n {
        return Some(data.to_vec());
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < data.len() {
        if i + 1 < data.len() && data[i] == data[i + 1] {
            let more = *data.get(i + 2)?;
            if more < 0.0 || more.fract() != 0.0 || more + 2.0 > (n - out.len()) as f64 {
                return None;
            }
            out.resize(out.len() + more as usize + 2, data[i]);
            i += 3;
        } else {
            out.push(data[i]);
            i += 1;
        }
        if out.len() > n {
            return None;
        }
    }
    if out.len() != n {
        return None;
    }
    let mut sum = 0.0;
    for v in &mut out {
        sum += *v;
        *v = sum;
    }
    Some(out)
}
