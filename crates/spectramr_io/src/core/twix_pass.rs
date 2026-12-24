//! The one pass over the selected imaging lines: each line's samples into the output and its
//! channel ids collected. Neighbouring lines are read in one pread of up to [`BATCH`] bytes, and
//! the lines are split over threads; the output does not depend on either.

use super::error::{Error, Result};
use super::scoped_par;
use super::select::Dim;
use super::twix::Twix;
use super::twix_meas::pread;
use super::twix_walk::Imaging;

const BATCH: u64 = 1 << 18;

impl Twix {
    /// Each selected line read once: its samples into `out` when given, and every channel id of
    /// the line, in channel order, returned as native-endian u16 bytes.
    pub(super) fn pass(&self, out: Option<&mut [u8]>) -> Result<Vec<u8>> {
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
        let ncha = usize::from(self.channels);
        let picked: Vec<usize> = dl.indices().collect();
        let mut ids = vec![0u8; picked.len() * ncha * 2];
        let bytes = picked.len().saturating_mul(line_len as usize);
        let threads = scoped_par::threads_for_bytes(bytes)?;
        let run = picked.len().div_ceil(threads).max(1);
        let mut samples = out.unwrap_or_default().chunks_mut((run * per).max(1));
        let jobs: Vec<_> = picked
            .chunks(run)
            .zip(ids.chunks_mut(run * ncha * 2))
            .map(|(lines, ids)| (lines, ids, samples.next().unwrap_or_default()))
            .collect();
        scoped_par::try_for_each_owned(jobs, threads, |(lines, ids, dst)| {
            self.pass_run(lines, line_len, ids, dst)
        })?;
        Ok(ids)
    }

    fn line(&self, li: usize) -> Result<&Imaging> {
        self.scan
            .lines
            .get(li)
            .ok_or_else(|| Error::Index(format!("imaging line {li} is not indexed")))
    }

    /// One thread's lines; `dst` is empty when no samples are wanted.
    fn pass_run(
        &self,
        lines: &[usize],
        line_len: u64,
        ids: &mut [u8],
        dst: &mut [u8],
    ) -> Result<()> {
        let (dc, ds) = (self.dims[1], self.dims[2]);
        let per = dc.count * ds.count * 8;
        let stride = self
            .fmt
            .stride(self.samples)
            .ok_or_else(|| Error::Value("TWIX channel stride overflows".into()))?;
        let ncha = usize::from(self.channels);
        let most = (BATCH / line_len.max(1)).max(1) as usize;
        let mut scratch = Vec::new();
        let mut first = 0;
        while first < lines.len() {
            let off = self.line(lines[first])?.off;
            // Extend the batch while the next selected line starts where this one ends.
            let mut n = 1;
            while n < most && first + n < lines.len() {
                if self.line(lines[first + n])?.off != off + n as u64 * line_len {
                    break;
                }
                n += 1;
            }
            scratch.resize(n * line_len as usize, 0);
            pread(&self.file, off, &mut scratch)?;
            for (q, line) in (first..).zip(scratch.chunks_exact(line_len as usize)) {
                for c in 0..ncha {
                    let at = self.id_at(c, stride);
                    let id = line
                        .get(at..at + 2)
                        .ok_or_else(|| Error::Value("channel id outside its line".into()))?;
                    ids[(q * ncha + c) * 2..][..2].copy_from_slice(id);
                }
                if !dst.is_empty() {
                    let dst = dst
                        .get_mut(q * per..(q + 1) * per)
                        .ok_or_else(|| Error::Value("output index outside its line".into()))?;
                    self.copy_samples(line, stride, (dc, ds), dst)?;
                }
            }
            first += n;
        }
        Ok(())
    }

    /// Byte offset in a line of channel `c`'s ChannelId.
    fn id_at(&self, c: usize, stride: u64) -> usize {
        self.fmt.lead() as usize + c * stride as usize + self.fmt.chan_id_at() as usize
    }

    fn copy_samples(
        &self,
        line: &[u8],
        stride: u64,
        (dc, ds): (Dim, Dim),
        dst: &mut [u8],
    ) -> Result<()> {
        for (q, c) in dc.indices().enumerate() {
            let base =
                self.fmt.lead() as usize + c * stride as usize + self.fmt.chan_header() as usize;
            if ds.is_unit() {
                let (at, n) = (base + 8 * ds.start, 8 * ds.count);
                let src = line
                    .get(at..at + n)
                    .ok_or_else(|| Error::Value("sample outside its line".into()))?;
                dst.get_mut(q * n..(q + 1) * n)
                    .ok_or_else(|| Error::Value("output index outside its line".into()))?
                    .copy_from_slice(src);
                continue;
            }
            for (r, s) in ds.indices().enumerate() {
                let at = base + 8 * s;
                let src = line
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
}
