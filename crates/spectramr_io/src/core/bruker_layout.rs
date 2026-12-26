//! Where the scans of a ParaVision `fid` or `rawdata.<job>` file lie, from `acqp` and `method`.
//!
//! One scan is `channels` vectors of `ACQ_size[0]` numbers (`fid`) or of the job's scan size
//! (`rawdata`), real and imaginary interleaved. In a `fid` with
//! `GO_block_size = Standard_KBlock_Format` each scan is padded to a multiple of 1024 bytes;
//! `continuous` files and rawdata jobs have no padding. The number type is `GO_raw_data_format`, or
//! the store mode of `ACQ_ScanPipeJobSettings`, or `ACQ_word_size` on ParaVision 360; the byte
//! order is `BYTORDA`. The file must hold exactly the scans the parameters declare.
//!
//! The layout follows brukerapi-python (MIT), its property tables and `docs/source/compatibility.rst`.

use super::dtype::DType;
use super::error::{Error, Result};
use super::jcampdx::Params;
use super::raw_vectors::Stored;
use std::path::Path;

const KBLOCK: u64 = 1024;

/// The parameter files of one experiment.
pub struct Experiment {
    pub acqp: Params,
    /// Absent in the oldest experiments; its parameters then read as absent.
    pub method: Params,
}

impl Experiment {
    pub fn read(dir: &Path) -> Result<Self> {
        let acqp = Params::read(&dir.join("acqp"))?.ok_or_else(|| {
            Error::Value(format!(
                "{} has no acqp file beside the raw data, so its layout is unknown",
                dir.display()
            ))
        })?;
        Ok(Experiment {
            acqp,
            method: Params::read(&dir.join("method"))?.unwrap_or_default(),
        })
    }

    pub fn word(&self, key: &str) -> Result<Option<String>> {
        self.acqp.string(key)
    }

    /// A count of at least 1, `default` when absent.
    pub fn count(&self, key: &str, default: usize) -> Result<usize> {
        match self.acqp.int(key)? {
            None => Ok(default),
            Some(v) => positive(key, v),
        }
    }

    fn required(&self, key: &str) -> Result<String> {
        self.word(key)?
            .ok_or_else(|| Error::Value(format!("acqp has no ##${key}")))
    }
}

fn positive(what: &str, v: i64) -> Result<usize> {
    usize::try_from(v)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::Value(format!("{what} is {v}, not a positive count")))
}

#[derive(Clone, Copy, Debug)]
pub struct Scans {
    pub stored: Stored,
    pub channels: usize,
    /// Bytes from one scan to the next.
    pub stride: u64,
    pub count: usize,
    /// Complex samples per second, when declared.
    pub bandwidth_hz: Option<f64>,
}

impl Scans {
    pub fn at(&self, scan: usize, channel: usize) -> u64 {
        let vector = (2 * self.stored.samples * self.stored.dtype.size()) as u64;
        scan as u64 * self.stride + channel as u64 * vector
    }
}

fn overflow() -> Error {
    Error::Value("the declared scan size overflows".into())
}

fn yes(words: &[&str]) -> usize {
    words
        .iter()
        .filter(|w| w.eq_ignore_ascii_case("yes"))
        .count()
}

/// `BYTORDA` and the number type of `GO_raw_data_format`, or of `ACQ_word_size` when it is absent.
fn number_type(exp: &Experiment) -> Result<DType> {
    if let Some(f) = exp.word("GO_raw_data_format")? {
        return match f.as_str() {
            "GO_16BIT_SGN_INT" => Ok(DType::I16),
            "GO_32BIT_SGN_INT" => Ok(DType::I32),
            "GO_32BIT_FLOAT" => Ok(DType::F32),
            _ => Err(Error::Unsupported(format!("GO_raw_data_format {f:?}"))),
        };
    }
    match exp.word("ACQ_word_size")?.as_deref() {
        Some("_16_BIT") => Ok(DType::I16),
        Some("_32_BIT") => Ok(DType::I32),
        Some(w) => Err(Error::Unsupported(format!("ACQ_word_size {w:?}"))),
        None => Err(Error::Value(
            "acqp has neither ##$GO_raw_data_format nor ##$ACQ_word_size".into(),
        )),
    }
}

fn big_endian(exp: &Experiment) -> Result<bool> {
    match exp.required("BYTORDA")?.as_str() {
        "little" => Ok(false),
        "big" => Ok(true),
        b => Err(Error::Value(format!("BYTORDA is {b:?}, not little or big"))),
    }
}

/// `words` numbers per channel and scan as complex samples.
fn complex_samples(exp: &Experiment, words: usize) -> Result<usize> {
    if let Some(m) = exp.word("AQ_mod")?.filter(|m| m == "qf") {
        return Err(Error::Unsupported(format!(
            "AQ_mod {m:?}: single-channel detection stores real samples only"
        )));
    }
    if words == 0 || !words.is_multiple_of(2) {
        return Err(Error::Value(format!(
            "a scan of {words} numbers per channel is no list of complex samples"
        )));
    }
    Ok(words / 2)
}

fn scans(
    (dtype, big_endian): (DType, bool),
    samples: usize,
    channels: usize,
    block: u64,
    count: usize,
) -> Result<Scans> {
    let stored = Stored {
        dtype,
        big_endian,
        samples,
    };
    let scan = stored
        .bytes()
        .and_then(|b| b.checked_mul(channels as u64))
        .ok_or_else(overflow)?;
    Ok(Scans {
        stored,
        channels,
        stride: scan.checked_next_multiple_of(block).ok_or_else(overflow)?,
        count,
        bandwidth_hz: None,
    })
}

/// The scans of a `fid` of `file_len` bytes.
pub fn fid(exp: &Experiment, file_len: u64) -> Result<Scans> {
    let size = exp.acqp.ints("ACQ_size")?.unwrap_or_default();
    let Some(&words) = size.first() else {
        return Err(Error::Unsupported(
            "fid without ##$ACQ_size (ParaVision 360 stores its scans in rawdata.job0)".into(),
        ));
    };
    let samples = complex_samples(exp, positive("ACQ_size[0]", words)?)?;
    let channels = match exp.method.int("PVM_EncNReceivers")? {
        Some(n) => positive("PVM_EncNReceivers", n)?,
        None => yes(&exp.acqp.values("ACQ_ReceiverSelect")?.unwrap_or_default()).max(1),
    };
    let block = match exp.word("GO_block_size")?.as_deref() {
        Some("Standard_KBlock_Format") => KBLOCK,
        Some("continuous") => 1,
        Some(b) => return Err(Error::Unsupported(format!("GO_block_size {b:?}"))),
        None => return Err(Error::Value("acqp has no ##$GO_block_size".into())),
    };
    let mut declared = exp
        .count("NI", 1)?
        .checked_mul(exp.count("NR", 1)?)
        .ok_or_else(overflow)?;
    for &n in &size[1..] {
        declared = positive("ACQ_size", n)?
            .checked_mul(declared)
            .ok_or_else(overflow)?;
    }
    let kind = (number_type(exp)?, big_endian(exp)?);
    let mut s = scans(kind, samples, channels, block, 0)?;
    s.count = (file_len / s.stride) as usize;
    if !file_len.is_multiple_of(s.stride) || s.count < declared {
        return Err(Error::Value(format!(
            "the fid has {file_len} bytes, but acqp declares {declared} scans of {} bytes \
             ({channels} channels x {samples} samples): truncated or stopped scan?",
            s.stride
        )));
    }
    s.bandwidth_hz = exp.acqp.float("SW_h")?.filter(|&h| h > 0.0);
    Ok(s)
}

/// One field of a job record as a number.
fn number<T: std::str::FromStr>(job: &[String], i: usize, what: &str) -> Result<T> {
    let f = job.get(i).map_or("", String::as_str);
    f.parse()
        .map_err(|_| Error::Value(format!("ACQ_jobs {what} is {f:?}, not a number")))
}

/// The scans of `rawdata.<job>` (`job0`, or the title of a named job).
pub fn rawdata(exp: &Experiment, job: &str, file_len: u64) -> Result<Scans> {
    let jobs = exp
        .acqp
        .structs("ACQ_jobs")?
        .ok_or_else(|| Error::Value("acqp has no ##$ACQ_jobs".into()))?;
    // ParaVision 6 and 7 write 8 fields, ParaVision 360 9: its last one is the job's title.
    let index = if jobs.iter().any(|j| j.len() == 9) {
        jobs.iter().position(|j| j.len() == 9 && j[8] == job)
    } else {
        job.strip_prefix("job").and_then(|n| n.parse().ok())
    };
    let (i, rec) = index
        .and_then(|i: usize| Some((i, jobs.get(i)?)))
        .ok_or_else(|| Error::Key(format!("ACQ_jobs declares no job {job:?}")))?;
    let titled = match rec.len() {
        8 => false,
        9 => true,
        n => {
            return Err(Error::Unsupported(format!(
                "ACQ_jobs record of {n} fields (8 or 9 are known)"
            )));
        }
    };
    let words = positive("ACQ_jobs scan size", number(rec, 0, "scan size")?)?;
    let count: i64 = number(rec, if titled { 6 } else { 7 }, "stored scans")?;
    let count = positive("ACQ_jobs stored scans", count)?;
    let settings = exp.acqp.structs("ACQ_ScanPipeJobSettings")?;
    let mode = settings
        .as_ref()
        .and_then(|s| s.get(i)?.get(1).map(String::as_str));
    let dtype = match mode {
        Some("STORE_64bit_float") => DType::F64,
        Some("STORE_32bit_signed") => DType::I32,
        Some(m) => return Err(Error::Unsupported(format!("raw data store mode {m:?}"))),
        None => number_type(exp)?,
    };
    let channel = if titled {
        number(rec, 7, "channel")?
    } else {
        1
    };
    let samples = complex_samples(exp, words)?;
    let kind = (dtype, big_endian(exp)?);
    let mut s = scans(kind, samples, job_receivers(exp, channel)?, 1, count)?;
    if s.stride.checked_mul(count as u64) != Some(file_len) {
        return Err(Error::Value(format!(
            "rawdata.{job} has {file_len} bytes, but ACQ_jobs declares {count} scans of {} bytes \
             ({} channels x {samples} samples): truncated or stopped scan?",
            s.stride, s.channels
        )));
    }
    s.bandwidth_hz = Some(number(rec, 5, "bandwidth")?).filter(|&h| h > 0.0);
    Ok(s)
}

/// The receivers a job on RF channel `channel` (1-based) stores.
fn job_receivers(exp: &Experiment, channel: usize) -> Result<usize> {
    let n = if let Some(v) = exp.acqp.values("ACQ_ReceiverSelectPerChan")? {
        let per = exp.acqp.dims("ACQ_ReceiverSelectPerChan");
        let per = per.last().copied().unwrap_or(v.len()).max(1);
        let row = channel
            .checked_sub(1)
            .and_then(|r| v.chunks(per).nth(r))
            .ok_or_else(|| {
                Error::Value(format!(
                    "ACQ_ReceiverSelectPerChan has no row for channel {channel}"
                ))
            })?;
        yes(row)
    } else if let Some(v) = exp.acqp.values("ACQ_ReceiverSelect")? {
        yes(&v)
    } else {
        exp.method.int("PVM_EncNReceivers")?.unwrap_or(1).max(0) as usize
    };
    if n == 0 {
        return Err(Error::Value("the job selects no receiver".into()));
    }
    Ok(n)
}
