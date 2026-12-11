//! Lossless PNG encoding for snapshots (8/16-bit grey, RGB, RGBA); writes exactly the path given. Defaults and their size evidence: `tests/test_writers.py`.

use super::names::{List, Names};
use png::{BitDepth, ColorType, Compression, Filter};

pub enum Pixels<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
}

const COMPRESSION: Names<Compression> = Names::pairs(
    &[
        ("fast", Compression::Fast),
        ("default", Compression::Balanced),
        ("best", Compression::High),
    ],
    "compression must be one of {legal}; got {name:?}",
    List::Plain,
);

const FILTER: Names<Filter> = Names::pairs(
    &[
        ("none", Filter::NoFilter),
        ("sub", Filter::Sub),
        ("adaptive", Filter::Adaptive),
    ],
    "filter must be one of {legal}; got {name:?}",
    List::Plain,
);

pub fn compression(name: &str) -> Result<Compression, String> {
    COMPRESSION.parse(name).map_err(|r| r.to_string())
}

pub fn filter(name: &str) -> Result<Filter, String> {
    FILTER.parse(name).map_err(|r| r.to_string())
}

/// `(height, width, colour)` for (H, W), (H, W, 1), (H, W, 3) or (H, W, 4).
pub fn layout(shape: &[usize]) -> Result<(u32, u32, ColorType), String> {
    let (h, w, c) = match *shape {
        [h, w] => (h, w, 1),
        [h, w, c] => (h, w, c),
        _ => return Err(format!("array must be (H, W) or (H, W, C), got {shape:?}")),
    };
    let colour = match c {
        1 => ColorType::Grayscale,
        3 => ColorType::Rgb,
        4 => ColorType::Rgba,
        _ => return Err(format!("channels must be 1, 3 or 4, got {c}")),
    };
    let dim = |v: usize| u32::try_from(v).ok().filter(|&v| v > 0);
    match (dim(h), dim(w)) {
        (Some(h), Some(w)) => Ok((h, w, colour)),
        _ => Err(format!("image must be non-empty and fit u32, got {h}x{w}")),
    }
}

pub fn encode(
    px: Pixels<'_>,
    shape: &[usize],
    comp: Compression,
    filt: Filter,
) -> Result<Vec<u8>, String> {
    let (h, w, colour) = layout(shape)?;
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(colour);
    enc.set_depth(match px {
        Pixels::U8(_) => BitDepth::Eight,
        Pixels::U16(_) => BitDepth::Sixteen,
    });
    enc.set_compression(comp);
    enc.set_filter(filt); // after: set_compression overwrites the filter
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    match px {
        Pixels::U8(s) => writer.write_image_data(s),
        // PNG stores 16-bit samples big-endian.
        Pixels::U16(s) => {
            let be: Vec<u8> = s.iter().flat_map(|v| v.to_be_bytes()).collect();
            writer.write_image_data(&be)
        }
    }
    .map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
#[path = "png_writer_tests.rs"]
mod tests;
