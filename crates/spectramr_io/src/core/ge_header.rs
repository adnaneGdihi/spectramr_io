//! The few fields of a GE P-file header the raw reader needs, for the header revisions whose offsets
//! are published under a permissive licence, and no others.
//!
//! A P-file starts with its revision (float32), and the place of every field depends on it. The
//! offsets are those of the Vespa project's field lists (BSD, as distributed with spec2nii) for
//! revisions 24 to 31, summed from their field sizes. Every other revision is refused by name.

use super::error::{Error, Result};
use super::le::{u16_at, u32_at};

/// Bytes read from the start of the file: past the last field of every known revision.
pub const HEAD: usize = 4096;

/// Byte offsets of the fields.
struct Offsets {
    off_data: usize,
    passes: usize,
    slices: usize,
    /// The slice count is 32-bit.
    wide_slices: bool,
    echoes: usize,
    frames: usize,
    frame_size: usize,
    point_size: usize,
    receivers: usize,
    spectral_width: usize,
}

/// Revisions 24 and 25.
const V24: Offsets = Offsets {
    off_data: 1468,
    passes: 64,
    slices: 68,
    wide_slices: false,
    echoes: 70,
    frames: 74,
    frame_size: 80,
    point_size: 82,
    receivers: 200,
    spectral_width: 368,
};
/// Revisions 26 to 28.000.
const V26: Offsets = Offsets {
    off_data: 4,
    passes: 140,
    slices: 144,
    wide_slices: false,
    echoes: 146,
    frames: 150,
    frame_size: 156,
    point_size: 158,
    receivers: 264,
    spectral_width: 432,
};
/// Revisions 28.002 to 31, whose slice count moved.
const V28: Offsets = Offsets {
    slices: 3200,
    wide_slices: true,
    ..V26
};

const V24_REVISIONS: [f32; 5] = [24.0, 25.001, 25.002, 25.003, 25.004];
const V26_REVISIONS: [f32; 6] = [26.0, 26.001, 26.002, 27.0, 27.001, 28.0];
const V28_REVISIONS: [f32; 6] = [28.002, 28.003, 29.1, 30.0, 30.1, 31.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub revision: f32,
    pub off_data: u64,
    pub slices: usize,
    pub echoes: usize,
    /// Phase-encoding frames, the baseline frame of each echo not counted.
    pub frames: usize,
    pub samples: usize,
    /// Bytes of one real number: 2 or 4.
    pub point_size: usize,
    pub channels: usize,
    pub first_receiver: usize,
    pub spectral_width: f32,
}

fn offsets(b: &[u8]) -> Result<(f32, &'static Offsets)> {
    let revision = f32::from_bits(u32_at(b, 0));
    for (known, at) in [
        (&V24_REVISIONS[..], &V24),
        (&V26_REVISIONS[..], &V26),
        (&V28_REVISIONS[..], &V28),
    ] {
        if known.iter().any(|k| (k - revision).abs() < 2e-4) {
            return Ok((revision, at));
        }
    }
    let plausible = (5.0..100.0).contains(&revision);
    Err(if plausible {
        Error::Unsupported(format!(
            "GE P-file header revision {revision:.3} (24.000, 25.001-25.004, 26.000-26.002, \
             27.000-27.001, 28.000, 28.002-28.003, 29.1, 30.0-30.1 and 31.0 are read); convert the \
             scan to ISMRMRD with GE's own tools"
        ))
    } else {
        Error::Value("not a GE P-file: it does not start with a header revision".into())
    })
}

/// The fields of the first [`HEAD`] bytes `b`, each checked to be a usable count.
pub fn parse(b: &[u8]) -> Result<Header> {
    let (revision, at) = offsets(b)?;
    let count = |what: &str, v: u32| match v {
        0 => Err(Error::Value(format!("GE P-file: {what} is 0"))),
        v => Ok(v as usize),
    };
    let small = |k: usize| u32::from(u16_at(b, k));
    let passes = small(at.passes);
    if passes > 1 {
        return Err(Error::Unsupported(format!(
            "GE P-file of {passes} passes (one pass is read: the slices of several are interleaved)"
        )));
    }
    let point_size = usize::from(u16_at(b, at.point_size));
    if point_size != 2 && point_size != 4 {
        return Err(Error::Value(format!(
            "GE P-file: point size {point_size} is not 2 or 4 bytes"
        )));
    }
    let (first, last) = (small(at.receivers), small(at.receivers + 2));
    if (1..4).any(|k| u32_at(b, at.receivers + 4 * k) != 0) {
        return Err(Error::Unsupported(
            "GE P-file with several receiver groups".into(),
        ));
    }
    let channels = last
        .checked_sub(first)
        .ok_or_else(|| Error::Value(format!("GE P-file: receivers {first} to {last}")))?;
    let slices = if at.wide_slices {
        u32_at(b, at.slices)
    } else {
        small(at.slices)
    };
    Ok(Header {
        revision,
        off_data: u64::from(u32_at(b, at.off_data)),
        slices: count("the slice count", slices)?,
        echoes: count("the echo count", small(at.echoes))?,
        frames: count("the frame count", small(at.frames))?,
        samples: count("the frame size", small(at.frame_size))?,
        point_size,
        channels: channels as usize + 1,
        first_receiver: first as usize,
        spectral_width: f32::from_bits(u32_at(b, at.spectral_width)),
    })
}
