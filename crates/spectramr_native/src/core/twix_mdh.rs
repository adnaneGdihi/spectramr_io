//! Siemens TWIX scan headers: the fields this reader needs, the EvalInfoMask rule, and the byte
//! layout of one line. Offsets follow twixtools `mdh_def.py` (`VB17_header`, `Scan_header`,
//! `Channel_header`); the EvalInfoMask bit numbers are twixtools' `mask_id` positions, which
//! mapVBVD `evalMDH` agrees with for every bit used here.
//!
//! A line is one readout of `UsedChannels` channels. VD/VE: a 192-byte scan header, then per
//! channel a 32-byte channel header and `8 x SamplesInScan` bytes of complex64. VB: per channel a
//! 128-byte MDH (the channel's ChannelId at 124) and its samples; the first MDH carries the line's
//! counters and flags. A line occupies `UsedChannels x (chan_header + 8 x samples)` bytes, plus the
//! 192-byte scan header for VD. twixtools and mapVBVD both advance by this, not by
//! FlagsAndDMALength, which the imaging check below compares against.

/// The two on-disk line layouts. VD and VE share one (both oracles read them identically), so the
/// header cannot tell them apart and they are reported together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Vb,
    Vd,
}

pub const COUNTER_NAMES: [&str; 14] = [
    "Lin", "Ave", "Sli", "Par", "Eco", "Phs", "Rep", "Set", "Seg", "Ida", "Idb", "Idc", "Idd",
    "Ide",
];

/// EvalInfoMask bit numbers (`1 << bit`).
pub const ACQEND: u32 = 0;
pub const RTFEEDBACK: u32 = 1;
pub const HPFEEDBACK: u32 = 2;
pub const SYNCDATA: u32 = 5;
pub const REFPHASESTABSCAN: u32 = 14;
pub const PHASESTABSCAN: u32 = 15;
pub const PHASCOR: u32 = 21;
pub const PATREFSCAN: u32 = 22;
pub const PATREFANDIMASCAN: u32 = 23;
pub const NOISEADJSCAN: u32 = 25;
/// Excluded by twixtools `is_image_scan`; mapVBVD does not test it (a known difference).
pub const NONAME60: u32 = 60;

/// `FlagsAndDMALength` keeps the length in its low 25 bits.
const DMA_MASK: u32 = (1 << 25) - 1;
const VD_SCAN_HEADER: u64 = 192;

/// What one line is, by the bit rule of twixtools `mdh_def.is_image_scan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Imaging,
    Noise,
    PhaseCorrection,
    PatRef,
    Feedback,
    Sync,
    AcqEnd,
    Other,
}

pub const CLASS_NAMES: [&str; 8] = [
    "imaging", "noise", "phascor", "patref", "feedback", "sync", "acqend", "other",
];

impl Class {
    pub fn index(self) -> usize {
        self as usize
    }
}

pub fn bit(n: u32) -> u64 {
    1u64 << n
}

fn set(mask: u64, n: u32) -> bool {
    mask & bit(n) != 0
}

/// The class of a line from its EvalInfoMask. ACQEND and sync lines win over the rest.
pub fn classify(mask: u64) -> Class {
    if set(mask, ACQEND) {
        Class::AcqEnd
    } else if set(mask, SYNCDATA) {
        Class::Sync
    } else if set(mask, RTFEEDBACK) || set(mask, HPFEEDBACK) {
        Class::Feedback
    } else if set(mask, NOISEADJSCAN) {
        Class::Noise
    } else if set(mask, PHASCOR) {
        Class::PhaseCorrection
    } else if set(mask, PATREFSCAN) && !set(mask, PATREFANDIMASCAN) {
        Class::PatRef
    } else if set(mask, REFPHASESTABSCAN) || set(mask, PHASESTABSCAN) || set(mask, NONAME60) {
        Class::Other
    } else {
        Class::Imaging
    }
}

/// The header fields of one line (or of one VB channel block), with the scan counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub dma: u32,
    pub timestamp: u32,
    pub scan_counter: u32,
    pub mask: u64,
    pub samples: u16,
    pub channels: u16,
    pub counters: [u16; 14],
}

impl Format {
    /// Bytes of the header at the start of a line (VD: the scan header; VB: the first MDH).
    pub fn head_len(self) -> u64 {
        match self {
            Format::Vb => 128,
            Format::Vd => VD_SCAN_HEADER,
        }
    }

    /// Bytes before each channel's samples.
    pub fn chan_header(self) -> u64 {
        match self {
            Format::Vb => 128,
            Format::Vd => 32,
        }
    }

    /// Offset of the ChannelId inside a channel header.
    pub fn chan_id_at(self) -> u64 {
        match self {
            Format::Vb => 124,
            Format::Vd => 24,
        }
    }

    /// Bytes from the start of a line to its first channel's header.
    pub fn lead(self) -> u64 {
        match self {
            Format::Vb => 0,
            Format::Vd => VD_SCAN_HEADER,
        }
    }

    /// Byte stride between channel headers: one channel header plus its samples.
    pub fn stride(self, samples: u16) -> Option<u64> {
        (samples as u64)
            .checked_mul(8)?
            .checked_add(self.chan_header())
    }

    /// The whole line, or `None` on overflow.
    pub fn line_bytes(self, samples: u16, channels: u16) -> Option<u64> {
        let body = self.stride(samples)?.checked_mul(u64::from(channels))?;
        self.lead().checked_add(body)
    }

    /// Head fields as the `Format` lays them out. `b` must hold at least `head_len()` bytes.
    pub fn parse_head(self, b: &[u8]) -> Head {
        let (eval, samples, channels, counters) = match self {
            Format::Vb => (20, 28, 30, 32),
            Format::Vd => (40, 48, 50, 52),
        };
        let mut counts = [0u16; 14];
        for (i, c) in counts.iter_mut().enumerate() {
            *c = le16(b, counters + 2 * i);
        }
        Head {
            dma: le32(b, 0),
            scan_counter: le32(b, 8),
            timestamp: le32(b, 12),
            mask: le64(b, eval),
            samples: le16(b, samples),
            channels: le16(b, channels),
            counters: counts,
        }
    }
}

/// The DMA length a header carries, in bytes.
pub fn dma_len(dma: u32) -> u64 {
    u64::from(dma & DMA_MASK)
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(take(b, at))
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(take(b, at))
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(take(b, at))
}

/// Bytes `at..at+N`. Callers pass buffers whose length `parse_head` checked, so the zero fallback
/// is a guard that cannot be reached from file contents.
fn take<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    b.get(at..at + N)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; N])
}
