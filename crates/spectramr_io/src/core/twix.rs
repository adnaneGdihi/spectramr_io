//! Siemens TWIX raw data (`.dat`, VB and VD/VE) as a `Reader`: the imaging lines of one
//! measurement as complex64 `[line, channel, sample]`.
//!
//! The measurement is the one named by the selector key (an index), else the last one, which is
//! the imaging scan after a noise-adjust scan in a multiraid file. The selection's first axis
//! indexes the imaging lines in file order; `attrs` carries the per-line record of the selected
//! lines (`line_counters` in the order `COUNTER_NAMES`, `line_flags` as the raw EvalInfoMask,
//! `line_scan_counter`, `line_timestamp`, `line_channel_ids`, `imaging_line_index`), the line
//! counts by class, the protocol scalars (`None` where absent) and the raw protocol text. The
//! physiological signals of the sync lines are read by `twix_pmu.rs`.
//!
//! Rules (twixtools `mdh_def.is_image_scan`, see `twix_mdh.rs`): ACQEND, sync, feedback,
//! noise-adjust, phase-correction, PAT reference-only, phase-stabilisation and noname60 lines are
//! not imaging. The imaging lines must share one channel count and one sample count, else
//! `NotImplementedError("ragged twix imaging lines ...")`. PackBit / packed readouts are refused.
//! VD and VE are not told apart (the layouts are identical in both oracles). A line flagged
//! REFLECT (EPI) is returned as stored, not reversed, and no cut-off or centre column is applied;
//! `line_flags` carries the mask for the caller to do both.
//!
//! Peak memory: `out + one batch per thread` (`twix_pass.rs`), plus the imaging index (about 60
//! bytes per imaging line) and the protocol text. `out` is `8 x selected lines x channels x
//! samples`, bounded by the file size because every imaging line exists in the file. The channel
//! ids sit inside those lines, so `read_with_attrs` takes them from the samples' read.
//!
//! Equivalence: bitwise against twixtools (test_twix.py). Not verified on a real Siemens file.

use super::dtype::DType;
use super::error::{Error, Result};
use super::reader::{Attr, Attrs, Layout, Order, Reader};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use super::twix_mdh::{CLASS_NAMES, COUNTER_NAMES, Format};
use super::twix_meas::{Measurement, Protocol, locate, protocol, read_header};
use super::twix_walk::{Scan, shape, walk};
use std::fs::File;
use std::path::Path;

pub struct Twix {
    pub(super) file: File,
    pub(super) fmt: Format,
    pub(super) samples: u16,
    pub(super) channels: u16,
    pub(super) scan: Scan,
    header: Vec<u8>,
    protocol: Protocol,
    measurement: usize,
    measurements: usize,
    pub(super) dims: Vec<Dim>,
    shape: Vec<usize>,
}

/// The measurement the selector key names, with its index; the last one when no key is given.
pub(super) fn measurement_index(
    key: Option<&str>,
    ms: &[Measurement],
) -> Result<(usize, Measurement)> {
    let index = match key {
        None => ms
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::Value("TWIX file holds no measurement".into()))?,
        Some(k) => k.parse::<usize>().map_err(|_| {
            Error::Value(format!("TWIX measurement key must be an index, got {k:?}"))
        })?,
    };
    let m = *ms.get(index).ok_or_else(|| {
        Error::Index(format!(
            "TWIX measurement {index} is out of range; the file holds {}",
            ms.len()
        ))
    })?;
    Ok((index, m))
}

impl Reader for Twix {
    const FORMAT: &'static str = "twix";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let file = staged::open(path)?;
        let len = file.metadata()?.len();
        let (is_vd, ms) = locate(&file, len)?;
        let fmt = if is_vd { Format::Vd } else { Format::Vb };
        let (measurement, m) = measurement_index(sel.key.as_deref(), &ms)?;
        let header = read_header(&file, m)?;
        let scan = walk(&file, fmt, m, header.len() as u64)?;
        let (samples, channels) = shape(&scan.lines)?;
        let lines = scan.lines.len();
        let bytes = lines
            .checked_mul(usize::from(channels))
            .and_then(|v| v.checked_mul(usize::from(samples)))
            .and_then(|v| v.checked_mul(8));
        if bytes.is_none_or(|b| b as u64 > len) {
            return Err(Error::Value(
                "imaging lines exceed the file size (corrupt header)".into(),
            ));
        }
        let dims = resolve(
            &sel.items,
            &[lines, usize::from(channels), usize::from(samples)],
        )?;
        let shape = out_shape(&dims);
        Ok(Twix {
            protocol: protocol(&header),
            file,
            fmt,
            samples,
            channels,
            scan,
            header,
            measurement,
            measurements: ms.len(),
            dims,
            shape,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: self.shape.clone(),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let ids = self.pass(None)?;
        self.attrs_of(ids)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.pass(Some(out)).map(drop)
    }

    fn read_with_attrs(self, out: &mut [u8]) -> Result<Attrs> {
        let ids = self.pass(Some(out))?;
        self.attrs_of(ids)
    }
}

impl Twix {
    /// The attrs of the selected lines; `ids` is the channel-id bytes `pass` collected for them.
    fn attrs_of(&self, ids: Vec<u8>) -> Result<Attrs> {
        let picked: Vec<usize> = self.dims[0].indices().collect();
        let k = picked.len();
        let ncha = usize::from(self.channels);
        let mut counters = Vec::with_capacity(k * 14 * 2);
        let mut flags = Vec::with_capacity(k * 8);
        let mut scan_counter = Vec::with_capacity(k * 4);
        let mut stamp = Vec::with_capacity(k * 4);
        let mut index = Vec::with_capacity(k * 8);
        for &li in &picked {
            let line = self
                .scan
                .lines
                .get(li)
                .ok_or_else(|| Error::Index(format!("imaging line {li} is not indexed")))?;
            for c in line.head.counters {
                counters.extend_from_slice(&c.to_ne_bytes());
            }
            flags.extend_from_slice(&line.head.mask.to_ne_bytes());
            scan_counter.extend_from_slice(&line.head.scan_counter.to_ne_bytes());
            stamp.extend_from_slice(&line.head.timestamp.to_ne_bytes());
            index.extend_from_slice(&(li as i64).to_ne_bytes());
        }
        let counts = self
            .scan
            .counts
            .iter()
            .enumerate()
            .map(|(i, &n)| (CLASS_NAMES[i].to_string(), Attr::Int(n as i64)))
            .collect();
        let p = &self.protocol;
        Ok(vec![
            ("format".into(), Attr::Str(format_name(self.fmt).into())),
            ("measurement".into(), Attr::Int(self.measurement as i64)),
            ("n_measurements".into(), Attr::Int(self.measurements as i64)),
            ("samples".into(), Attr::Int(i64::from(self.samples))),
            ("channels".into(), Attr::Int(i64::from(self.channels))),
            ("lines".into(), Attr::Dict(counts)),
            ("protocol_text".into(), Attr::Bytes(self.header.clone())),
            ("protocol_channels".into(), Attr::None),
            ("base_resolution".into(), Attr::from(p.base_resolution)),
            ("readout_fov_mm".into(), Attr::from(p.readout_fov_mm)),
            ("phase_fov_mm".into(), Attr::from(p.phase_fov_mm)),
            ("tr_us".into(), Attr::from(p.tr_us)),
            ("te_us".into(), Attr::from(p.te_us)),
            ("flip_deg".into(), Attr::from(p.flip_deg)),
            ("field_strength_t".into(), Attr::from(p.field_strength_t)),
            (
                "line_counter_names".into(),
                Attr::Tuple(COUNTER_NAMES.iter().map(|&n| Attr::from(n)).collect()),
            ),
            (
                "line_counters".into(),
                array(DType::U16, &[k, 14], counters),
            ),
            ("line_flags".into(), array(DType::U64, &[k], flags)),
            (
                "line_scan_counter".into(),
                array(DType::U32, &[k], scan_counter),
            ),
            ("line_timestamp".into(), array(DType::U32, &[k], stamp)),
            ("imaging_line_index".into(), array(DType::I64, &[k], index)),
            (
                "line_channel_ids".into(),
                array(DType::U16, &[k, ncha], ids),
            ),
        ])
    }
}

pub(super) fn format_name(fmt: Format) -> &'static str {
    match fmt {
        Format::Vb => "VB",
        Format::Vd => "VD/VE",
    }
}

pub(super) fn array(dt: DType, shape: &[usize], bytes: Vec<u8>) -> Attr {
    Attr::Array(dt, shape.to_vec(), bytes)
}
