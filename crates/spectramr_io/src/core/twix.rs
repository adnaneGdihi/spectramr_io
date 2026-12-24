//! Siemens TWIX raw data (`.dat`, VB and VD/VE) as a `Reader`: the imaging lines of one
//! measurement as complex64 `[line, channel, sample]`.
//!
//! The measurement is the one named by the selector key (an index), else the last one, which is
//! the imaging scan after a noise-adjust scan in a multiraid file. The selection's first axis
//! indexes the imaging lines in file order; `attrs` carries the per-line record of the selected
//! lines (`line_counters` in the order `COUNTER_NAMES`, `line_flags` as the raw EvalInfoMask,
//! `line_scan_counter`, `line_timestamp`, `line_channel_ids`, `imaging_line_index`), the line
//! counts by class, the protocol scalars (`None` where absent) and the raw protocol text.
//!
//! Rules (twixtools `mdh_def.is_image_scan`, see `twix_mdh.rs`): ACQEND, sync, feedback,
//! noise-adjust, phase-correction, PAT reference-only, phase-stabilisation and noname60 lines are
//! not imaging. The imaging lines must share one channel count and one sample count, else
//! `NotImplementedError("ragged twix imaging lines ...")`. PackBit / packed readouts are refused.
//! VD and VE are not told apart (the layouts are identical in both oracles). A line flagged
//! REFLECT (EPI) is returned as stored, not reversed, and no cut-off or centre column is applied;
//! `line_flags` carries the mask for the caller to do both.
//!
//! Peak memory: `out + one line` (each selected line is read in one pread into scratch of
//! `UsedChannels x (chan_header + 8 x samples) [+ 192 for VD]` bytes), plus the imaging index
//! (about 60 bytes per imaging line) and the protocol text. `out` is `8 x selected lines x
//! channels x samples`, bounded by the file size because every imaging line exists in the file.
//! The channel ids sit inside those lines, so `read_with_attrs` takes them from the samples' read:
//! one read per line. No threads: a forked DataLoader worker reads the same bytes.
//!
//! Equivalence: bitwise against twixtools (test_twix.py). Not verified on a real Siemens file.

use super::dtype::DType;
use super::error::{Error, Result};
use super::reader::{Attr, Attrs, Layout, Order, Reader};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use super::twix_mdh::{CLASS_NAMES, COUNTER_NAMES, Format};
use super::twix_meas::{Protocol, locate, pread, protocol, read_header};
use super::twix_walk::{Scan, shape, walk};
use std::fs::File;
use std::path::Path;

pub struct Twix {
    file: File,
    fmt: Format,
    samples: u16,
    channels: u16,
    scan: Scan,
    header: Vec<u8>,
    protocol: Protocol,
    measurement: usize,
    measurements: usize,
    dims: Vec<Dim>,
    shape: Vec<usize>,
}

/// The measurement index the selector key names; the last measurement when no key is given.
fn measurement_index(key: Option<&str>, count: usize) -> Result<usize> {
    match key {
        None => count
            .checked_sub(1)
            .ok_or_else(|| Error::Value("TWIX file holds no measurement".into())),
        Some(k) => k
            .parse::<usize>()
            .map_err(|_| Error::Value(format!("TWIX measurement key must be an index, got {k:?}"))),
    }
}

impl Reader for Twix {
    const FORMAT: &'static str = "twix";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let file = staged::open(path)?;
        let len = file.metadata()?.len();
        let (is_vd, ms) = locate(&file, len)?;
        let fmt = if is_vd { Format::Vd } else { Format::Vb };
        let measurement = measurement_index(sel.key.as_deref(), ms.len())?;
        let m = *ms.get(measurement).ok_or_else(|| {
            Error::Index(format!(
                "TWIX measurement {measurement} is out of range; the file holds {}",
                ms.len()
            ))
        })?;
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
    fn stride(&self) -> Result<u64> {
        self.fmt
            .stride(self.samples)
            .ok_or_else(|| Error::Value("TWIX channel stride overflows".into()))
    }

    /// Each selected line read once: its samples into `out` when given, and every channel id of
    /// the line, in channel order, appended to the returned native-endian u16 bytes.
    fn pass(&self, mut out: Option<&mut [u8]>) -> Result<Vec<u8>> {
        if !cfg!(target_endian = "little") {
            return Err(Error::Unsupported("big-endian host".into()));
        }
        let (dl, dc, ds) = (self.dims[0], self.dims[1], self.dims[2]);
        let per = dc.count * ds.count * 8;
        if out.as_deref().is_some_and(|o| o.len() != per * dl.count) {
            return Err(Error::Value("output buffer has the wrong size".into()));
        }
        let line_len = self
            .fmt
            .line_bytes(self.samples, self.channels)
            .ok_or_else(|| Error::Value("TWIX line size overflows".into()))?;
        let mut scratch = vec![0u8; line_len as usize];
        let stride = self.stride()?;
        let ncha = usize::from(self.channels);
        let mut ids = Vec::with_capacity(dl.count * ncha * 2);
        for (q, li) in dl.indices().enumerate() {
            let line = self
                .scan
                .lines
                .get(li)
                .ok_or_else(|| Error::Index(format!("imaging line {li} is not indexed")))?;
            pread(&self.file, line.off, &mut scratch)?;
            for c in 0..ncha {
                let at = self.id_at(c, stride);
                ids.extend_from_slice(
                    scratch
                        .get(at..at + 2)
                        .ok_or_else(|| Error::Value("channel id outside its line".into()))?,
                );
            }
            if let (Some(out), true) = (out.as_deref_mut(), per > 0) {
                let dst = out
                    .get_mut(q * per..(q + 1) * per)
                    .ok_or_else(|| Error::Value("output index outside its line".into()))?;
                self.copy_samples(&scratch, stride, (dc, ds), dst)?;
            }
        }
        Ok(ids)
    }

    /// Byte offset in a line of channel `c`'s ChannelId.
    fn id_at(&self, c: usize, stride: u64) -> usize {
        self.fmt.lead() as usize + c * stride as usize + self.fmt.chan_id_at() as usize
    }

    fn copy_samples(
        &self,
        scratch: &[u8],
        stride: u64,
        (dc, ds): (Dim, Dim),
        dst: &mut [u8],
    ) -> Result<()> {
        for (q, c) in dc.indices().enumerate() {
            let base =
                self.fmt.lead() as usize + c * stride as usize + self.fmt.chan_header() as usize;
            if ds.is_unit() {
                let (at, n) = (base + 8 * ds.start, 8 * ds.count);
                let src = scratch
                    .get(at..at + n)
                    .ok_or_else(|| Error::Value("sample outside its line".into()))?;
                dst.get_mut(q * n..(q + 1) * n)
                    .ok_or_else(|| Error::Value("output index outside its line".into()))?
                    .copy_from_slice(src);
                continue;
            }
            for (r, s) in ds.indices().enumerate() {
                let at = base + 8 * s;
                let src = scratch
                    .get(at..at + 8)
                    .ok_or_else(|| Error::Value("sample outside its line".into()))?;
                let o = (q * ds.count + r) * 8;
                dst.get_mut(o..o + 8)
                    .ok_or_else(|| Error::Value("output index outside its line".into()))?
                    .copy_from_slice(src);
            }
        }
        Ok(())
    }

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
            ("base_resolution".into(), opt_int(p.base_resolution)),
            ("readout_fov_mm".into(), Attr::from(p.readout_fov_mm)),
            ("phase_fov_mm".into(), Attr::from(p.phase_fov_mm)),
            ("tr_us".into(), opt_int(p.tr_us)),
            ("te_us".into(), opt_int(p.te_us)),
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

fn format_name(fmt: Format) -> &'static str {
    match fmt {
        Format::Vb => "VB",
        Format::Vd => "VD/VE",
    }
}

fn opt_int(v: Option<i64>) -> Attr {
    v.map_or(Attr::None, Attr::Int)
}

fn array(dt: DType, shape: &[usize], bytes: Vec<u8>) -> Attr {
    Attr::Array(dt, shape.to_vec(), bytes)
}
