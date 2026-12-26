//! DICOM RLE Lossless (PS3.5 Annex G): a 64-byte header of up to 15 segment offsets, then one
//! PackBits segment per byte of the sample, most significant byte first.

use super::dicom_codec::FrameSpec;
use super::error::Error;

type Res<T> = Result<T, Error>;

fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(format!("RLE: {msg}")))
}

/// Fill every `step`-th byte of `out` from the PackBits stream `seg`.
fn unpack(seg: &[u8], out: &mut [u8], step: usize) -> Res<()> {
    let need = out.len().div_ceil(step);
    let mut dst = out.iter_mut().step_by(step);
    let (mut i, mut done) = (0, 0);
    while done < need {
        let Some(&c) = seg.get(i) else {
            return bad(format!("a segment ends after {done} of {need} samples"));
        };
        i += 1;
        match c {
            0..=127 => {
                let n = usize::from(c) + 1;
                let Some(lit) = seg.get(i..i + n) else {
                    return bad(format!("a segment ends after {done} of {need} samples"));
                };
                dst.by_ref().zip(lit).for_each(|(d, &v)| *d = v);
                i += n;
                done += n;
            }
            128 => {}
            _ => {
                let n = 257 - usize::from(c);
                let Some(&v) = seg.get(i) else {
                    return bad(format!("a segment ends after {done} of {need} samples"));
                };
                dst.by_ref().take(n).for_each(|d| *d = v);
                i += 1;
                done += n;
            }
        }
    }
    if done > need {
        return bad(format!("a segment holds more than {need} samples"));
    }
    Ok(())
}

pub fn decode(data: &[u8], spec: FrameSpec) -> Res<Vec<u8>> {
    let Some((head, _)) = data.split_first_chunk::<64>() else {
        return bad(format!("{} bytes hold no 64-byte header", data.len()));
    };
    let word = |k: usize| {
        let b = [
            head[4 * k],
            head[4 * k + 1],
            head[4 * k + 2],
            head[4 * k + 3],
        ];
        u32::from_le_bytes(b) as usize
    };
    let n = word(0);
    if n != spec.size {
        return bad(format!("{n} segments for {}-byte samples", spec.size));
    }
    let mut out = vec![0u8; spec.pixels() * spec.size];
    for k in 0..n {
        let lo = word(k + 1);
        let hi = if k + 1 < n { word(k + 2) } else { data.len() };
        let seg = data.get(lo..hi).filter(|_| lo >= 64);
        let Some(seg) = seg else {
            return bad(format!("segment {k} at {lo}..{hi} lies outside the frame"));
        };
        // Segment 0 is the most significant byte, which is the last of a little-endian sample.
        unpack(seg, &mut out[n - 1 - k..], n)?;
    }
    Ok(out)
}
